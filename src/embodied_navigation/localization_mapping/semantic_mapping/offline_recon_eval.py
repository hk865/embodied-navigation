"""Pure-CPU offline 3D geometric reconstruction evaluator.

Computes strict reference-truth geometry metrics against a held-out ground-truth
triangle mesh (e.g. exported from native USD) and measured free-space rays,
without ever exposing ground-truth geometry to reconstruction or alignment:

1. Deterministic 3D Voxel IoU (both surface voxel IoU and Z-parity solid IoU)
   on a shared origin-locked integer lattice (zero coordinate bias).
2. Bidirectional area-weighted Chamfer Distance (Accuracy / Completeness /
   Symmetric L1 & L2-RMS) and F-score@tau.
3. Free-Space Intrusion Rate via exact vectorized Moller-Trumbore ray-triangle
   intersection against observed camera/LiDAR rays (excluding endpoint margin).
4. Serialized storage footprint, element/byte compression ratio, and stage timings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .object_mesh_memory import TriangleMesh


@dataclass(frozen=True)
class FreeSpaceRay:
    """Observed camera/LiDAR ray segment in world frame."""

    origin_world: tuple[float, float, float]
    hit_world: tuple[float, float, float]
    surface_margin_m: float = 0.05
    start_skip_m: float = 0.05
    observation_id: str = ""

    @property
    def direction_and_range(self) -> tuple[np.ndarray, float]:
        orig = np.asarray(self.origin_world, dtype=np.float64).reshape(3)
        hit = np.asarray(self.hit_world, dtype=np.float64).reshape(3)
        delta = hit - orig
        dist = float(np.linalg.norm(delta))
        if dist <= 1e-12:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
        return delta / dist, dist


@dataclass(frozen=True)
class VoxelIoUMetrics:
    voxel_size_m: float
    pred_surface_voxels: int
    gt_surface_voxels: int
    surface_intersection_voxels: int
    surface_union_voxels: int
    surface_voxel_iou: float
    pred_solid_voxels: int
    gt_solid_voxels: int
    solid_intersection_voxels: int
    solid_union_voxels: int
    solid_voxel_iou: float


@dataclass(frozen=True)
class ChamferMetrics:
    num_samples: int
    tau_m: float
    accuracy_mean_m: float
    accuracy_rms_m: float
    completeness_mean_m: float
    completeness_rms_m: float
    chamfer_l1_mean_m: float
    chamfer_l1_sum_m: float
    chamfer_l2_sq_m2: float
    chamfer_rmse_m: float
    precision_at_tau: float
    recall_at_tau: float
    f_score_at_tau: float


@dataclass(frozen=True)
class FreeSpaceIntrusionMetrics:
    num_rays: int
    num_valid_rays: int
    num_intruded_rays: int
    free_space_intrusion_rate: float
    mean_intrusion_depth_m: float
    mean_intrusion_depth_all_rays_m: float
    max_intrusion_depth_m: float


@dataclass(frozen=True)
class OfflineReconEvalReport:
    voxel_iou: VoxelIoUMetrics
    chamfer: ChamferMetrics
    free_space: FreeSpaceIntrusionMetrics
    pred_num_vertices: int
    pred_num_faces: int
    gt_num_vertices: int
    gt_num_faces: int
    storage_bytes: int
    storage_mb: float
    raw_point_bytes: int
    compression_ratio_elements: float
    compression_ratio_bytes: float
    stage_timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "voxel_iou": asdict(self.voxel_iou),
            "chamfer": asdict(self.chamfer),
            "free_space": asdict(self.free_space),
            "pred_num_vertices": self.pred_num_vertices,
            "pred_num_faces": self.pred_num_faces,
            "gt_num_vertices": self.gt_num_vertices,
            "gt_num_faces": self.gt_num_faces,
            "storage_bytes": self.storage_bytes,
            "storage_mb": self.storage_mb,
            "raw_point_bytes": self.raw_point_bytes,
            "compression_ratio_elements": self.compression_ratio_elements,
            "compression_ratio_bytes": self.compression_ratio_bytes,
            "stage_timings_s": dict(self.stage_timings_s),
        }


def _validate_mesh_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(v) == 0 or len(f) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)
    valid_idx = (
        (f[:, 0] >= 0)
        & (f[:, 1] >= 0)
        & (f[:, 2] >= 0)
        & (f[:, 0] < len(v))
        & (f[:, 1] < len(v))
        & (f[:, 2] < len(v))
        & (f[:, 0] != f[:, 1])
        & (f[:, 1] != f[:, 2])
        & (f[:, 2] != f[:, 0])
    )
    f = f[valid_idx]
    if len(f) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    f = f[area2 > 1e-12]
    return v, f


def sample_mesh_surface_uniform(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_samples: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Sample points uniformly by triangle area using Osada barycentric sampling."""
    n_samples = int(num_samples)
    if n_samples <= 0:
        raise ValueError("num_samples must be positive")
    v, f = _validate_mesh_arrays(vertices, faces)
    if len(f) == 0:
        return np.empty((0, 3), dtype=np.float64)

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    if total_area <= 1e-12:
        return np.empty((0, 3), dtype=np.float64)

    probs = areas / total_area
    rng = np.random.default_rng(int(seed))
    tri_idx = rng.choice(len(f), size=n_samples, replace=True, p=probs)
    r1 = rng.random(n_samples)
    r2 = rng.random(n_samples)
    sr1 = np.sqrt(r1)
    w0 = 1.0 - sr1
    w1 = sr1 * (1.0 - r2)
    w2 = sr1 * r2
    return (
        w0[:, None] * v0[tri_idx]
        + w1[:, None] * v1[tri_idx]
        + w2[:, None] * v2[tri_idx]
    )


def raycast_triangles_moller_trumbore(
    origins: np.ndarray,
    directions: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_t: np.ndarray | float = 0.05,
    max_t: np.ndarray | float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore first-hit distances for a batch of rays.

    Returns ``(hit_mask, first_hit_t)`` with shape ``(R,)``. Non-hitting rays
    carry ``first_hit_t = inf``.
    """
    orig = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    n_rays = len(orig)
    if n_rays == 0:
        return np.zeros(0, dtype=bool), np.empty(0, dtype=np.float64)

    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    valid_dir = norms[:, 0] > 1e-12
    dirs_unit = np.divide(dirs, np.maximum(norms, 1e-12))

    min_arr = np.broadcast_to(np.asarray(min_t, dtype=np.float64), (n_rays,))
    max_arr = np.broadcast_to(np.asarray(max_t, dtype=np.float64), (n_rays,))

    hit_mask = np.zeros(n_rays, dtype=bool)
    first_t = np.full(n_rays, np.inf, dtype=np.float64)

    v, f = _validate_mesh_arrays(vertices, faces)
    if len(f) == 0:
        return hit_mask, first_t

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Mesh-level AABB fast reject per ray
    mesh_min = v.min(axis=0) - 1e-6
    mesh_max = v.max(axis=0) + 1e-6

    # Process rays in vectorized batches (B, F, 3) for fast CPU ray-triangle intersection
    batch_size = max(1, min(64, 131072 // max(1, len(f))))
    eps = 1e-9
    for start in range(0, n_rays, batch_size):
        end = min(start + batch_size, n_rays)
        b_valid = valid_dir[start:end] & (max_arr[start:end] > min_arr[start:end])
        if not np.any(b_valid):
            continue
        ro_b = orig[start:end][b_valid]  # (B, 3)
        rd_b = dirs_unit[start:end][b_valid]  # (B, 3)
        rmin_b = min_arr[start:end][b_valid]
        rmax_b = max_arr[start:end][b_valid]

        # Vectorized slab test against overall mesh AABB
        inv_d = np.where(np.abs(rd_b) > 1e-12, 1.0 / np.where(np.abs(rd_b) > 1e-12, rd_b, 1.0), np.inf)
        t0_all = (mesh_min[None, :] - ro_b) * inv_d
        t1_all = (mesh_max[None, :] - ro_b) * inv_d
        parallel = np.abs(rd_b) <= 1e-12
        outside_parallel = parallel & ((ro_b < mesh_min[None, :]) | (ro_b > mesh_max[None, :]))
        t_enter = np.max(np.where(parallel, -np.inf, np.minimum(t0_all, t1_all)), axis=1)
        t_exit = np.min(np.where(parallel, np.inf, np.maximum(t0_all, t1_all)), axis=1)
        aabb_hit = (~np.any(outside_parallel, axis=1)) & (np.maximum(t_enter, rmin_b) <= np.minimum(t_exit, rmax_b))
        if not np.any(aabb_hit):
            continue

        sub_indices = np.where(b_valid)[0][aabb_hit] + start
        ro = ro_b[aabb_hit]  # (K, 3)
        rd = rd_b[aabb_hit]  # (K, 3)
        rmin = rmin_b[aabb_hit][:, None]  # (K, 1)
        rmax = rmax_b[aabb_hit][:, None]  # (K, 1)

        # Broadcast (K, F, 3)
        h = np.cross(rd[:, None, :], e2[None, :, :])
        a = np.einsum("fi,kfi->kf", e1, h)
        ok = np.abs(a) > eps
        safe_a = np.where(ok, a, 1.0)
        inv_a = np.where(ok, 1.0 / safe_a, 0.0)
        s = ro[:, None, :] - v0[None, :, :]
        u = inv_a * np.einsum("kfi,kfi->kf", s, h)
        ok &= (u >= -1e-7) & (u <= 1.0 + 1e-7)
        q = np.cross(s, e1[None, :, :])
        vb = inv_a * np.einsum("kfi,ki->kf", q, rd)
        ok &= (vb >= -1e-7) & ((u + vb) <= 1.0 + 1e-7)
        t = inv_a * np.einsum("fi,kfi->kf", e2, q)
        ok &= (t >= rmin) & (t <= rmax)

        t_masked = np.where(ok, t, np.inf)
        best_t = np.min(t_masked, axis=1)
        has_hit = np.isfinite(best_t)
        if np.any(has_hit):
            hit_global = sub_indices[has_hit]
            hit_mask[hit_global] = True
            first_t[hit_global] = best_t[has_hit]

    return hit_mask, first_t


def _surface_voxels_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    voxel_size_m: float,
) -> set[tuple[int, int, int]]:
    """Deterministically voxelize triangle surfaces onto global zero-origin lattice."""
    v, f = _validate_mesh_arrays(vertices, faces)
    if len(f) == 0:
        return set()
    vm = float(voxel_size_m)
    step = max(1e-4, 0.35 * vm)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    l01 = np.linalg.norm(v1 - v0, axis=1)
    l02 = np.linalg.norm(v2 - v0, axis=1)
    l12 = np.linalg.norm(v2 - v1, axis=1)
    max_edge = np.maximum(l01, np.maximum(l02, l12))
    n_divs = np.maximum(1, np.ceil(max_edge / step).astype(np.int32))

    voxel_chunks: list[np.ndarray] = []
    # Small/medium triangles: vectorized barycentric grid per division count
    small_mask = n_divs <= 48
    for nd in np.unique(n_divs[small_mask]):
        tri_ids = np.where(small_mask & (n_divs == nd))[0]
        us: list[float] = []
        vs: list[float] = []
        for i in range(int(nd) + 1):
            for j in range(int(nd) + 1 - i):
                us.append(float(i) / float(nd))
                vs.append(float(j) / float(nd))
        u_arr = np.asarray(us, dtype=np.float64)[None, :, None]
        v_arr = np.asarray(vs, dtype=np.float64)[None, :, None]
        w_arr = 1.0 - u_arr - v_arr
        pts = (
            w_arr * v0[tri_ids][:, None, :]
            + u_arr * v1[tri_ids][:, None, :]
            + v_arr * v2[tri_ids][:, None, :]
        ).reshape(-1, 3)
        keys = np.floor(pts / vm).astype(np.int64)
        voxel_chunks.append(np.unique(keys, axis=0))

    # Large triangles (nd > 48, e.g. 10m+ floor/wall quads): uncapped row-wise scanline sampling
    for ti in np.where(~small_mask)[0].tolist():
        nd = int(n_divs[ti])
        p0, p1, p2 = v0[ti], v1[ti], v2[ti]
        e1 = p1 - p0
        e2 = p2 - p0
        inv_nd = 1.0 / float(nd)
        tri_keys: list[np.ndarray] = []
        for i in range(nd + 1):
            u_val = float(i) * inv_nd
            j_count = nd + 1 - i
            v_vals = np.arange(j_count, dtype=np.float64) * inv_nd
            pts = (p0 + u_val * e1)[None, :] + v_vals[:, None] * e2[None, :]
            tri_keys.append(np.floor(pts / vm).astype(np.int64))
        if tri_keys:
            voxel_chunks.append(np.unique(np.vstack(tri_keys), axis=0))

    if not voxel_chunks:
        return set()
    all_keys = np.unique(np.vstack(voxel_chunks), axis=0)
    return {(int(r[0]), int(r[1]), int(r[2])) for r in all_keys.tolist()}


def _solid_voxels_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    voxel_size_m: float,
    surface_voxels: set[tuple[int, int, int]],
) -> set[tuple[int, int, int]]:
    """Fill closed connected components via signed Z-winding intervals (handles stacked/overlapping solids)."""
    v, f = _validate_mesh_arrays(vertices, faces)
    if len(f) == 0 or not surface_voxels:
        return set(surface_voxels)

    # Identify closed edge-connected components using position-welded vertex IDs
    _, _, v_inv = np.unique(np.round(v / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f_weld = v_inv[f]
    n_f = len(f_weld)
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

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(n_f):
        i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            ek = (a, b) if a < b else (b, a)
            edge_faces.setdefault(ek, []).append(fi)
    for flist in edge_faces.values():
        first = flist[0]
        for other in flist[1:]:
            _union(first, other)

    comps: dict[int, list[int]] = {}
    for fi in range(n_f):
        comps.setdefault(_find(fi), []).append(fi)

    vm = float(voxel_size_m)
    solid = set(surface_voxels)

    for comp_fis in comps.values():
        comp_edge_counts: dict[tuple[int, int], int] = {}
        for fi in comp_fis:
            i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                ek = (a, b) if a < b else (b, a)
                comp_edge_counts[ek] = comp_edge_counts.get(ek, 0) + 1
        if any((cnt % 2) != 0 for cnt in comp_edge_counts.values()):
            # Open surface (e.g. floor/ceiling/partial shell): do not fill exterior air
            continue

        cf = f[np.asarray(comp_fis, dtype=np.int64)]
        v0 = v[cf[:, 0]]
        v1 = v[cf[:, 1]]
        v2 = v[cf[:, 2]]
        # Component signed volume determines whether face winding is outward (+1) or inverted (-1)
        c_mean = v0.mean(axis=0)
        vol6 = float(np.sum(np.einsum("ij,ij->i", v0 - c_mean, np.cross(v1 - c_mean, v2 - c_mean))))
        orient_sign = -1 if vol6 < -1e-10 else 1

        tri_xmin = np.minimum(v0[:, 0], np.minimum(v1[:, 0], v2[:, 0]))
        tri_xmax = np.maximum(v0[:, 0], np.maximum(v1[:, 0], v2[:, 0]))
        tri_ymin = np.minimum(v0[:, 1], np.minimum(v1[:, 1], v2[:, 1]))
        tri_ymax = np.maximum(v0[:, 1], np.maximum(v1[:, 1], v2[:, 1]))

        ix_lo = int(math.floor(float(tri_xmin.min()) / vm))
        ix_hi = int(math.floor(float(tri_xmax.max()) / vm))
        iy_lo = int(math.floor(float(tri_ymin.min()) / vm))
        iy_hi = int(math.floor(float(tri_ymax.max()) / vm))

        for ix in range(ix_lo, ix_hi + 1):
            xc = (float(ix) + 0.5) * vm + 1e-7
            x_cand = (tri_xmin <= xc) & (tri_xmax >= xc)
            if not np.any(x_cand):
                continue
            for iy in range(iy_lo, iy_hi + 1):
                yc = (float(iy) + 0.5) * vm + 1.3e-7
                cand = np.where(x_cand & (tri_ymin <= yc) & (tri_ymax >= yc))[0]
                if len(cand) == 0:
                    continue
                p0 = v0[cand]
                p1 = v1[cand]
                p2 = v2[cand]
                e0x, e0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
                e1x, e1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
                # 2D determinant equals outward face normal Z-component: (e0 x e1)_z
                det = e0x * e1y - e0y * e1x
                ok = np.abs(det) > 1e-12
                if not np.any(ok):
                    continue
                p0, p1, p2, det = p0[ok], p1[ok], p2[ok], det[ok]
                dx = xc - p0[:, 0]
                dy = yc - p0[:, 1]
                inv_det = 1.0 / det
                u = (dx * (p2[:, 1] - p0[:, 1]) - dy * (p2[:, 0] - p0[:, 0])) * inv_det
                w = ((p1[:, 0] - p0[:, 0]) * dy - (p1[:, 1] - p0[:, 1]) * dx) * inv_det
                inside = (u >= 0.0) & (w >= 0.0) & ((u + w) <= 1.0)
                if not np.any(inside):
                    continue
                z_hits = (
                    (1.0 - u[inside] - w[inside]) * p0[inside, 2]
                    + u[inside] * p1[inside, 2]
                    + w[inside] * p2[inside, 2]
                )
                det_hits = det[inside] * float(orient_sign)
                order = np.argsort(z_hits)
                z_sorted = z_hits[order].tolist()
                det_sorted = det_hits[order].tolist()

                # Keep both +Z and -Z crossings at coplanar shared interfaces, while deduplicating same-sign edge splits
                events: list[tuple[float, int]] = []
                for zv, dv in zip(z_sorted, det_sorted):
                    # Outward normal -Z (dv < 0) enters solid (+1 winding); +Z (dv > 0) exits solid (-1 winding)
                    delta_w = 1 if dv < 0.0 else -1
                    if any(abs(zv - ez) <= 1e-6 and ed == delta_w for ez, ed in events):
                        continue
                    events.append((zv, delta_w))

                if len(events) < 2:
                    continue
                winding = 0
                for idx_e in range(len(events) - 1):
                    winding += events[idx_e][1]
                    if winding > 0:
                        z_lo = events[idx_e][0]
                        z_hi = events[idx_e + 1][0]
                        if z_hi <= z_lo + 1e-7:
                            continue
                        iz_lo = int(math.floor(z_lo / vm))
                        iz_hi = int(math.floor(z_hi / vm))
                        for iz in range(iz_lo, iz_hi + 1):
                            zc = (float(iz) + 0.5) * vm
                            if z_lo <= zc <= z_hi:
                                solid.add((ix, iy, iz))
    return solid


def compute_voxel_iou(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    voxel_size_m: float = 0.05,
) -> VoxelIoUMetrics:
    """Compute surface and solid 3D Voxel IoU on an identical origin-locked lattice."""
    vm = float(voxel_size_m)
    if not math.isfinite(vm) or vm <= 0.0:
        raise ValueError("voxel_size_m must be finite and positive")

    pred_surf = _surface_voxels_from_mesh(pred_vertices, pred_faces, vm)
    gt_surf = _surface_voxels_from_mesh(gt_vertices, gt_faces, vm)
    surf_inter = len(pred_surf & gt_surf)
    surf_union = len(pred_surf | gt_surf)
    surf_iou = float(surf_inter) / float(surf_union) if surf_union > 0 else 0.0

    pred_solid = _solid_voxels_from_mesh(pred_vertices, pred_faces, vm, pred_surf)
    gt_solid = _solid_voxels_from_mesh(gt_vertices, gt_faces, vm, gt_surf)
    solid_inter = len(pred_solid & gt_solid)
    solid_union = len(pred_solid | gt_solid)
    solid_iou = float(solid_inter) / float(solid_union) if solid_union > 0 else 0.0

    return VoxelIoUMetrics(
        voxel_size_m=vm,
        pred_surface_voxels=len(pred_surf),
        gt_surface_voxels=len(gt_surf),
        surface_intersection_voxels=surf_inter,
        surface_union_voxels=surf_union,
        surface_voxel_iou=round(surf_iou, 6),
        pred_solid_voxels=len(pred_solid),
        gt_solid_voxels=len(gt_solid),
        solid_intersection_voxels=solid_inter,
        solid_union_voxels=solid_union,
        solid_voxel_iou=round(solid_iou, 6),
    )


def compute_chamfer_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    num_samples: int = 8000,
    tau_m: float = 0.05,
    seed: int = 0,
) -> ChamferMetrics:
    """Compute bidirectional area-weighted Chamfer distance and F-score@tau."""
    tau = float(tau_m)
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau_m must be finite and positive")

    pred_pts = sample_mesh_surface_uniform(pred_vertices, pred_faces, num_samples, seed=seed)
    gt_pts = sample_mesh_surface_uniform(gt_vertices, gt_faces, num_samples, seed=seed + 1)
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return ChamferMetrics(
            num_samples=int(num_samples),
            tau_m=tau,
            accuracy_mean_m=float("inf"),
            accuracy_rms_m=float("inf"),
            completeness_mean_m=float("inf"),
            completeness_rms_m=float("inf"),
            chamfer_l1_mean_m=float("inf"),
            chamfer_l1_sum_m=float("inf"),
            chamfer_l2_sq_m2=float("inf"),
            chamfer_rmse_m=float("inf"),
            precision_at_tau=0.0,
            recall_at_tau=0.0,
            f_score_at_tau=0.0,
        )

    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)
    d_p2g, _ = gt_tree.query(pred_pts, k=1)
    d_g2p, _ = pred_tree.query(gt_pts, k=1)

    acc_mean = float(np.mean(d_p2g))
    comp_mean = float(np.mean(d_g2p))
    acc_rms = float(np.sqrt(np.mean(d_p2g * d_p2g)))
    comp_rms = float(np.sqrt(np.mean(d_g2p * d_g2p)))
    chamfer_l1_mean = 0.5 * (acc_mean + comp_mean)
    chamfer_l1_sum = acc_mean + comp_mean
    chamfer_l2_sq = 0.5 * (float(np.mean(d_p2g * d_p2g)) + float(np.mean(d_g2p * d_g2p)))
    chamfer_rmse = math.sqrt(chamfer_l2_sq)

    prec = float(np.mean(d_p2g <= tau))
    rec = float(np.mean(d_g2p <= tau))
    f_score = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0

    return ChamferMetrics(
        num_samples=int(num_samples),
        tau_m=tau,
        accuracy_mean_m=round(acc_mean, 6),
        accuracy_rms_m=round(acc_rms, 6),
        completeness_mean_m=round(comp_mean, 6),
        completeness_rms_m=round(comp_rms, 6),
        chamfer_l1_mean_m=round(chamfer_l1_mean, 6),
        chamfer_l1_sum_m=round(chamfer_l1_sum, 6),
        chamfer_l2_sq_m2=round(chamfer_l2_sq, 8),
        chamfer_rmse_m=round(chamfer_rmse, 6),
        precision_at_tau=round(prec, 6),
        recall_at_tau=round(rec, 6),
        f_score_at_tau=round(f_score, 6),
    )


def compute_free_space_intrusion(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    rays: Sequence[FreeSpaceRay],
) -> FreeSpaceIntrusionMetrics:
    """Measure how often and how deeply predicted mesh intrudes observed free-space rays."""
    n_rays = len(rays)
    if n_rays == 0:
        return FreeSpaceIntrusionMetrics(
            num_rays=0,
            num_valid_rays=0,
            num_intruded_rays=0,
            free_space_intrusion_rate=0.0,
            mean_intrusion_depth_m=0.0,
            mean_intrusion_depth_all_rays_m=0.0,
            max_intrusion_depth_m=0.0,
        )

    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    min_ts: list[float] = []
    max_ts: list[float] = []
    for r in rays:
        d_vec, dist = r.direction_and_range
        t_free = dist - float(r.surface_margin_m)
        t_start = float(r.start_skip_m)
        if t_free > t_start + 1e-6:
            origins.append(np.asarray(r.origin_world, dtype=np.float64).reshape(3))
            dirs.append(d_vec)
            min_ts.append(t_start)
            max_ts.append(t_free)

    n_valid = len(origins)
    if n_valid == 0:
        return FreeSpaceIntrusionMetrics(
            num_rays=n_rays,
            num_valid_rays=0,
            num_intruded_rays=0,
            free_space_intrusion_rate=0.0,
            mean_intrusion_depth_m=0.0,
            mean_intrusion_depth_all_rays_m=0.0,
            max_intrusion_depth_m=0.0,
        )

    max_t_arr = np.asarray(max_ts, dtype=np.float64)
    hit_mask, first_t = raycast_triangles_moller_trumbore(
        np.vstack(origins),
        np.vstack(dirs),
        pred_vertices,
        pred_faces,
        min_t=np.asarray(min_ts, dtype=np.float64),
        max_t=max_t_arr,
    )
    n_intruded = int(np.count_nonzero(hit_mask))
    if n_intruded == 0:
        return FreeSpaceIntrusionMetrics(
            num_rays=n_rays,
            num_valid_rays=n_valid,
            num_intruded_rays=0,
            free_space_intrusion_rate=0.0,
            mean_intrusion_depth_m=0.0,
            mean_intrusion_depth_all_rays_m=0.0,
            max_intrusion_depth_m=0.0,
        )

    depths = np.maximum(0.0, max_t_arr[hit_mask] - first_t[hit_mask])
    return FreeSpaceIntrusionMetrics(
        num_rays=n_rays,
        num_valid_rays=n_valid,
        num_intruded_rays=n_intruded,
        free_space_intrusion_rate=round(float(n_intruded) / float(n_valid), 6),
        mean_intrusion_depth_m=round(float(np.mean(depths)), 6),
        mean_intrusion_depth_all_rays_m=round(float(np.sum(depths)) / float(n_valid), 6),
        max_intrusion_depth_m=round(float(np.max(depths)), 6),
    )


class OfflineReconEvaluator:
    """Reference-truth offline evaluator for 3D mesh reconstruction and asset export."""

    def __init__(
        self,
        *,
        voxel_size_m: float = 0.05,
        chamfer_samples: int = 8000,
        f_score_tau_m: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.voxel_size_m = float(voxel_size_m)
        self.chamfer_samples = int(chamfer_samples)
        self.f_score_tau_m = float(f_score_tau_m)
        self.seed = int(seed)

    def evaluate(
        self,
        *,
        pred_mesh: TriangleMesh | tuple[np.ndarray, np.ndarray],
        gt_mesh: TriangleMesh | tuple[np.ndarray, np.ndarray],
        free_space_rays: Sequence[FreeSpaceRay] = (),
        storage_bytes: int | None = None,
        raw_points_count: int = 0,
        stage_timings_s: Mapping[str, float] | None = None,
    ) -> OfflineReconEvalReport:
        t0 = time.perf_counter()
        if isinstance(pred_mesh, TriangleMesh):
            pv, pf = pred_mesh.vertices, pred_mesh.faces
            pc = pred_mesh.colors_rgb
        else:
            pv, pf = pred_mesh
            pc = np.empty((len(pv), 3), dtype=np.uint8)

        if isinstance(gt_mesh, TriangleMesh):
            gv, gf = gt_mesh.vertices, gt_mesh.faces
        else:
            gv, gf = gt_mesh

        pv_clean, pf_clean = _validate_mesh_arrays(pv, pf)
        gv_clean, gf_clean = _validate_mesh_arrays(gv, gf)

        voxel_iou = compute_voxel_iou(
            pv_clean, pf_clean, gv_clean, gf_clean, voxel_size_m=self.voxel_size_m
        )
        chamfer = compute_chamfer_metrics(
            pv_clean,
            pf_clean,
            gv_clean,
            gf_clean,
            num_samples=self.chamfer_samples,
            tau_m=self.f_score_tau_m,
            seed=self.seed,
        )
        free_space = compute_free_space_intrusion(pv_clean, pf_clean, free_space_rays)

        inferred_bytes = int(pv_clean.nbytes + pf_clean.nbytes + np.asarray(pc).nbytes)
        actual_bytes = inferred_bytes if storage_bytes is None else int(storage_bytes)
        # Raw RGB-XYZ point cloud baseline: 3 float64 coords + 3 uint8 RGB = 27 bytes/point
        raw_pts = max(0, int(raw_points_count))
        raw_bytes = raw_pts * 27
        elem_ratio = (
            float(raw_pts) / float(max(1, len(pv_clean)))
            if raw_pts > 0
            else 1.0
        )
        byte_ratio = (
            float(raw_bytes) / float(max(1, actual_bytes))
            if raw_bytes > 0
            else 1.0
        )

        timings = {str(k): round(float(v), 6) for k, v in (stage_timings_s or {}).items()}
        timings["eval_s"] = round(time.perf_counter() - t0, 6)

        return OfflineReconEvalReport(
            voxel_iou=voxel_iou,
            chamfer=chamfer,
            free_space=free_space,
            pred_num_vertices=int(len(pv_clean)),
            pred_num_faces=int(len(pf_clean)),
            gt_num_vertices=int(len(gv_clean)),
            gt_num_faces=int(len(gf_clean)),
            storage_bytes=actual_bytes,
            storage_mb=round(float(actual_bytes) / (1024.0 * 1024.0), 6),
            raw_point_bytes=raw_bytes,
            compression_ratio_elements=round(elem_ratio, 3),
            compression_ratio_bytes=round(byte_ratio, 3),
            stage_timings_s=timings,
        )
