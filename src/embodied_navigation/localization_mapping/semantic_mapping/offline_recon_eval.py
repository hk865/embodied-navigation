"""Pure-CPU offline 3D geometric reconstruction evaluator.

Computes strict reference-truth geometry metrics against a held-out ground-truth
triangle mesh (e.g. exported from native USD) and measured free-space rays,
without ever exposing ground-truth geometry to reconstruction or alignment:

1. Deterministic 3D Voxel IoU (both surface voxel IoU and shell-filled solid IoU)
   on a shared origin-locked integer lattice (zero coordinate bias).
2. Bidirectional area-weighted Chamfer Distance (Accuracy / Completeness /
   Symmetric L1 & L2-RMS) and F-score@tau.
3. Free-Space Intrusion Rate via exact vectorized Moller-Trumbore ray-triangle
   intersection against observed camera/LiDAR rays (excluding endpoint margin).
4. Serialized storage footprint, element/byte compression ratio, and stage timings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_fill_holes, label
from scipy.spatial import cKDTree

from .hybrid_store.raycast_io import _AnchorBVH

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
    surface_voxel_iou: float | None
    pred_solid_voxels: int
    gt_solid_voxels: int
    solid_intersection_voxels: int
    solid_union_voxels: int
    solid_voxel_iou: float | None
    status: str


@dataclass(frozen=True)
class ChamferMetrics:
    num_samples: int
    tau_m: float
    accuracy_mean_m: float | None
    accuracy_rms_m: float | None
    completeness_mean_m: float | None
    completeness_rms_m: float | None
    chamfer_l1_mean_m: float | None
    chamfer_l1_sum_m: float | None
    chamfer_l2_sq_m2: float | None
    chamfer_rmse_m: float | None
    precision_at_tau: float | None
    recall_at_tau: float | None
    f_score_at_tau: float | None
    status: str
    num_pred_samples: int
    num_gt_samples: int


@dataclass(frozen=True)
class FreeSpaceIntrusionMetrics:
    num_rays: int
    num_valid_rays: int
    num_intruded_rays: int
    free_space_intrusion_rate: float | None
    mean_intrusion_depth_m: float | None
    mean_intrusion_depth_all_rays_m: float | None
    max_intrusion_depth_m: float | None
    status: str
    num_surface_crossings: int
    surface_crossing_rate: float | None
    num_starts_inside: int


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
    storage_source: str
    mesh_array_bytes: int
    storage_mb: float
    raw_point_bytes: int
    compression_ratio_elements: float | None
    compression_ratio_bytes: float | None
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
            "storage_source": self.storage_source,
            "mesh_array_bytes": self.mesh_array_bytes,
            "raw_point_bytes": self.raw_point_bytes,
            "compression_ratio_elements": self.compression_ratio_elements,
            "compression_ratio_bytes": self.compression_ratio_bytes,
            "stage_timings_s": dict(self.stage_timings_s),
        }


def _validated_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(v) == 0 or len(f) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=int)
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
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=int)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    keep = np.isfinite(area2) & (area2 > 1e-12)
    return v, f[keep], np.flatnonzero(valid_idx)[keep]


def _validate_mesh_arrays(vertices, faces):
    return _validated_faces(vertices, faces)[:2]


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


def _closed_components(v: np.ndarray, f: np.ndarray) -> list[np.ndarray]:
    """Edge-connected face groups with balanced oriented incidence."""
    _, welded = np.unique(v, axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    parent = list(range(len(f)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = {}
    for i, (a, b, c) in enumerate(welded[f].tolist()):
        for x, y in ((a, b), (b, c), (c, a)):
            key = (min(x, y), max(x, y))
            previous, balance = edges.get(key, (i, 0))
            parent[root(i)] = root(previous)
            edges[key] = previous, balance + (1 if x < y else -1)

    open_roots = {root(i) for i, balance in edges.values() if balance}
    groups = {}
    for i in range(len(f)):
        group = root(i)
        if group not in open_roots:
            groups.setdefault(group, []).append(i)
    shells = []
    for ids in groups.values():
        faces = welded[f[ids]]
        _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
        if np.all(counts % 2 == 0):
            # An exactly doubled, oppositely wound open skin can balance every
            # edge. Reject the zero-thickness skin, but keep duplicated solids.
            parity = ((faces[:, 0] > faces[:, 1]).astype(int)
                      + (faces[:, 0] > faces[:, 2]) + (faces[:, 1] > faces[:, 2])) % 2
            if np.all(np.bincount(inverse.reshape(-1), weights=1 - 2 * parity) == 0):
                continue
        triangles = v[f[ids]]
        normal = np.cross(triangles[0, 1] - triangles[0, 0], triangles[0, 2] - triangles[0, 0])
        offsets = triangles - triangles[0, 0]
        tol = 32 * np.finfo(float).eps * np.max(np.abs(offsets)) * np.linalg.norm(normal)
        if np.any(np.abs(offsets @ normal) > tol):
            shells.append(np.asarray(ids))
    return shells


def _inside_shell(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Integer winding by oriented solid angle, also valid for shared interfaces."""
    inside = np.zeros(len(points), dtype=bool)
    lower = triangles.min(axis=(0, 1))
    upper = triangles.max(axis=(0, 1))
    ids = np.flatnonzero(np.all((points > lower) & (points < upper), axis=1))
    batch = max(1, 16384 // len(triangles))
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        a, b, c = (triangles[None, :, k] - points[chunk, None] for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        dot = lambda x, y: np.einsum("...i,...i->...", x, y)
        numerator = dot(a, np.cross(b, c))
        denominator = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        inside[chunk] = np.abs(np.sum(np.arctan2(numerator, denominator), axis=1)) > np.pi
    return inside


def _shell_forest(v, shells):
    """Immediate enclosing shell. Intersecting solids retain independent roots."""
    vertices = [v[np.unique(shell)] for shell in shells]
    bounds = [(pts.min(axis=0), pts.max(axis=0)) for pts in vertices]
    queries = {}

    def edges_hit(source, target):
        if target not in queries:
            queries[target] = TriangleQuery(v, shells[target])
        faces = shells[source]
        pairs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        edges = np.unique(np.sort(pairs, axis=1), axis=0)
        starts, ends = v[edges[:, 0]], v[edges[:, 1]]
        return queries[target].first_hit(starts, ends - starts, 0., 1.)[0].any()

    parents = []
    for i, (lo, hi) in enumerate(bounds):
        enclosing = [j for j, (outer_lo, outer_hi) in enumerate(bounds)
                     if np.all(lo > outer_lo) and np.all(hi < outer_hi)]
        enclosing.sort(key=lambda j: np.prod(bounds[j][1] - bounds[j][0]))
        # A concave outer shell may cut across a face even if it contains all
        # the inner vertices. Check intersections in both edge/triangle orders.
        parent = next((j for j in enclosing if _inside_shell(vertices[i], v[shells[j]]).all()
                       and not edges_hit(i, j) and not edges_hit(j, i)), None)
        parents.append(parent)
    return parents


def _distance_sq_to_triangles(points, triangles):
    """Exact D(point,triangle)^2 for every source point / target face pair."""
    diff = points[:, None] - triangles[None, :, 0]
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    normal = np.cross(ab, ac)
    normal_sq = np.einsum("fi,fi->f", normal, normal)
    dot = lambda a, b: np.einsum("pfi,fi->pf", a, b)
    u = dot(diff, np.cross(ac, normal)) / normal_sq
    v = dot(diff, np.cross(normal, ab)) / normal_sq
    best = np.where((u >= 0) & (v >= 0) & (u + v <= 1), dot(diff, normal)**2 / normal_sq, np.inf)
    for i in range(3):
        edge = triangles[:, (i + 1) % 3] - triangles[:, i]
        delta = points[:, None] - triangles[None, :, i]
        t = np.clip(dot(delta, edge) / np.einsum("fi,fi->f", edge, edge), 0, 1)
        residual = delta - t[:, :, None] * edge
        best = np.minimum(best, np.einsum("pfi,pfi->pf", residual, residual))
    return best


class TriangleQuery:
    """Reusable local-frame triangle BVH. Ray parameters preserve direction scale."""

    def __init__(self, vertices, faces):
        self.vertices, self.faces, self.original_ids = _validated_faces(vertices, faces)
        self.triangles = self.vertices[self.faces]
        self.tree = (_AnchorBVH(self.triangles, self.original_ids, self.original_ids)
                     if len(self.faces) else None)

    @cached_property
    def _vertex_tree(self):
        return cKDTree(self.vertices[np.unique(self.faces)])

    @cached_property
    def _shells_and_parents(self):
        shells = [self.faces[ids] for ids in _closed_components(self.vertices, self.faces)]
        return shells, _shell_forest(self.vertices, shells)

    def contains(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        shells, parents = self._shells_and_parents
        roots = {}
        for i, shell in enumerate(shells):
            root = i
            while parents[root] is not None:
                root = parents[root]
            if root not in roots:
                roots[root] = np.zeros(len(points), dtype=bool)
            roots[root] ^= _inside_shell(points, self.vertices[shell])
        return np.logical_or.reduce(list(roots.values()), axis=0) if roots else np.zeros(len(points), bool)

    def closest_distances(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.tree is None:
            return np.full(len(points), np.inf)
        best = np.square(self._vertex_tree.query(points)[0])
        pending = [(0, np.arange(len(points)))]
        while pending:
            node, ids = pending.pop()
            lo, hi, children, faces = self.tree.nodes[node]
            delta = np.maximum(0, np.maximum(lo - points[ids], points[ids] - hi))
            ids = ids[np.einsum("ij,ij->i", delta, delta) <= best[ids]]
            if children and len(ids):
                pending.extend((child, ids) for child in children)
            elif len(ids):
                for start in range(0, len(ids), 1024):
                    chunk = ids[start:start + 1024]
                    sq = _distance_sq_to_triangles(points[chunk], self.triangles[faces])
                    best[chunk] = np.minimum(best[chunk], np.min(sq, axis=1))
        return np.sqrt(best)

    def first_hit_faces(self, origins, directions, min_t=0.05, max_t=20.0):
        origins = np.asarray(origins, dtype=float).reshape(-1, 3)
        directions = np.asarray(directions, dtype=float).reshape(-1, 3)
        count = len(origins)
        lower = np.broadcast_to(min_t, (count,))
        best = np.broadcast_to(max_t, (count,)).astype(float).copy()
        indices = np.full(count, -1, dtype=int)
        pending = [(0, np.arange(count))] if self.tree is not None else []
        eps = 32 * np.finfo(float).eps
        while pending:
            node, ids = pending.pop()
            lo, hi, children, faces = self.tree.nodes[node]
            d, o = directions[ids], origins[ids]
            parallel = d == 0
            divisor = np.where(parallel, 1., d)
            t0, t1 = (lo - o) / divisor, (hi - o) / divisor
            near = np.max(np.where(parallel, -np.inf, np.minimum(t0, t1)), axis=1)
            far = np.min(np.where(parallel, np.inf, np.maximum(t0, t1)), axis=1)
            valid = ~np.any(parallel & ((o < lo) | (o > hi)), axis=1)
            ids = ids[valid & (np.maximum(near, lower[ids]) <= np.minimum(far, best[ids]))]
            if not len(ids):
                continue
            if children:
                pending.extend((child, ids) for child in children)
                continue
            e1, e2 = self.tree.e1[faces], self.tree.e2[faces]
            for start in range(0, len(ids), 1024):
                chunk = ids[start:start + 1024]
                d = directions[chunk, None]
                h = np.cross(d, e2)
                det = np.einsum("rfi,fi->rf", h, e1)
                ok = np.abs(det) > eps * self.tree.scale[faces] * np.linalg.norm(d, axis=2)
                divisor = np.where(ok, det, 1.)
                s = origins[chunk, None] - self.tree.a[faces]
                q = np.cross(s, e1)
                u = np.einsum("rfi,rfi->rf", s, h) / divisor
                v = np.einsum("rfi,ri->rf", q, d[:, 0]) / divisor
                t = np.einsum("rfi,fi->rf", q, e2) / divisor
                ok &= (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
                ok &= (t >= lower[chunk, None]) & (t <= best[chunk, None])
                depths = np.where(ok, t, np.inf)
                nearest = depths.min(axis=1)
                hit = np.isfinite(nearest)
                # Resolve identical depths by original face ID across leaves.
                chosen = np.min(np.where(depths == nearest[:, None], self.original_ids[faces],
                                         np.iinfo(np.int64).max), axis=1)
                hit &= (nearest < best[chunk]) | (indices[chunk] < 0) | (chosen < indices[chunk])
                best[chunk[hit]], indices[chunk[hit]] = nearest[hit], chosen[hit]
        hit = indices >= 0
        return hit, np.where(hit, best, np.inf), indices

    def first_hit(self, origins, directions, min_t=0.05, max_t=20.0):
        return self.first_hit_faces(origins, directions, min_t, max_t)[:2]


def raycast_triangles_moller_trumbore(origins, directions, vertices, faces, *, min_t=0.05, max_t=20.0):
    """Return metric first-hit distances, normalizing input ray directions."""
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    return TriangleQuery(vertices, faces).first_hit(origins, directions / np.where(lengths, lengths, 1),
                                                   min_t, max_t)


def _triangle_voxels(triangle):
    """Scan strips on the dominant projection; test closed voxel boxes by SAT."""
    origin = np.floor(triangle.min(axis=0)).astype(np.int64)
    tri = triangle - origin
    edges = np.roll(tri, -1, axis=0) - tri
    normal = np.cross(edges[0], edges[1])
    z = int(np.argmax(np.abs(normal)))
    x, y = (z + 1) % 3, (z + 2) % 3
    # Pad only for roundoff at shared grid boundaries (both touching cells count).
    tol = 32 * np.finfo(float).eps * max(1., np.max(np.abs(triangle)))
    axes = np.vstack((np.eye(3), normal, np.cross(edges[:, None], np.eye(3)).reshape(-1, 3)))
    dots = tri @ axes.T
    radius = (0.5 + tol) * np.abs(axes).sum(axis=1)
    lower, upper = dots.min(axis=0) - radius, dots.max(axis=0) + radius
    rows = np.arange(int(np.ceil(tri[:, x].min() - tol)) - 1,
                     int(np.floor(tri[:, x].max() + tol)) + 1)
    ymin, ymax = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
    for a, b in zip(tri, np.roll(tri, -1, axis=0)):
        # Clip each edge against every unit-width projected strip.
        if a[x] > b[x]:
            a, b = b, a
        active = (rows <= b[x] + tol) & (rows + 1 >= a[x] - tol)
        if a[x] == b[x]:
            lo, hi = min(a[y], b[y]), max(a[y], b[y])
        else:
            ends = np.clip(np.stack((rows[active], rows[active] + 1)), a[x], b[x])
            ys = a[y] + (ends - a[x]) / (b[x] - a[x]) * (b[y] - a[y])
            lo, hi = ys.min(axis=0), ys.max(axis=0)
        ymin[active] = np.minimum(ymin[active], lo)
        ymax[active] = np.maximum(ymax[active], hi)
    valid = np.isfinite(ymin)
    y0 = np.ceil(ymin[valid] - tol).astype(np.int64) - 1
    y1 = np.floor(ymax[valid] + tol).astype(np.int64)
    lengths = y1 - y0 + 1
    xx = np.repeat(rows[valid], lengths)
    yy = np.arange(len(xx)) + np.repeat(y0 - np.cumsum(lengths) + lengths, lengths)
    center_z = tri[0, z] - ((xx + .5 - tri[0, x]) * normal[x] +
                            (yy + .5 - tri[0, y]) * normal[y]) / normal[z]
    spread = .5 * (abs(normal[x]) + abs(normal[y])) / abs(normal[z])
    z0 = np.ceil(center_z - spread - tol).astype(np.int64) - 1
    z1 = np.floor(center_z + spread + tol).astype(np.int64)
    lengths = z1 - z0 + 1
    cells = np.empty((lengths.sum(), 3), dtype=np.int64)
    cells[:, x], cells[:, y] = np.repeat(xx, lengths), np.repeat(yy, lengths)
    cells[:, z] = np.arange(len(cells)) + np.repeat(z0 - np.cumsum(lengths) + lengths, lengths)
    # Limit the temporary axis-projection matrix on large floors.
    for start in range(0, len(cells), 8192):
        chunk = cells[start:start + 8192]
        projection = np.einsum("ij,kj->ik", chunk + .5, axes)
        overlap = np.all((projection >= lower) & (projection <= upper), axis=1)
        yield from map(tuple, (chunk[overlap] + origin).tolist())


def _surface_voxels_from_mesh(vertices, faces, voxel_size_m):
    v, f = _validate_mesh_arrays(vertices, faces)
    surface = set()
    for tri in v[f] / voxel_size_m:
        surface.update(_triangle_voxels(tri))
    return surface


def _voxelize_mesh(vertices, faces, voxel_size_m):
    v, f = _validate_mesh_arrays(vertices, faces)
    groups = _closed_components(v, f)
    shells = [f[ids] for ids in groups]
    open_faces = np.ones(len(f), dtype=bool)
    for ids in groups:
        open_faces[ids] = False
    surface_voxels = _surface_voxels_from_mesh(v, f[open_faces], voxel_size_m)
    parents = _shell_forest(v, shells)
    root_interiors = {}
    for i, shell in enumerate(shells):
        skin = _surface_voxels_from_mesh(v, shell, voxel_size_m)
        surface_voxels.update(skin)
        keys = np.array(list(skin))
        lo, hi = keys.min(axis=0) - 1, keys.max(axis=0) + 1
        occupied = np.zeros(hi - lo + 1, dtype=bool)
        occupied[tuple((keys - lo).T)] = True
        # The one-cell exterior border is free; scipy's default is 6-connected.
        regions, count = label(binary_fill_holes(occupied) & ~occupied)
        if count == 0:
            continue
        # A sub-voxel gap can close under conservative rasterization. Check
        # one continuous-space witness per disconnected pocket before filling.
        cells = np.argwhere(regions)
        region_ids = regions[tuple(cells.T)]
        _, first = np.unique(region_ids, return_index=True)
        witnesses = (lo + cells[first] + 0.5) * voxel_size_m
        accepted = _inside_shell(witnesses, v[shell])
        interior = lo + cells[accepted[region_ids - 1]]
        root = i
        while parents[root] is not None:
            root = parents[root]
        root_interiors.setdefault(root, set()).symmetric_difference_update(map(tuple, interior.tolist()))
    return surface_voxels, surface_voxels.union(*root_interiors.values())


def _mesh_status(pred_count, gt_count):
    if pred_count and gt_count:
        return "ok"
    if pred_count:
        return "empty_ground_truth"
    return "empty_prediction" if gt_count else "both_empty"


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

    pred_surf, pred_solid = _voxelize_mesh(pred_vertices, pred_faces, vm)
    gt_surf, gt_solid = _voxelize_mesh(gt_vertices, gt_faces, vm)
    surf_inter = len(pred_surf & gt_surf)
    surf_union = len(pred_surf | gt_surf)
    surf_iou = float(surf_inter) / float(surf_union) if surf_union > 0 else 0.0

    solid_inter = len(pred_solid & gt_solid)
    solid_union = len(pred_solid | gt_solid)
    solid_iou = float(solid_inter) / float(solid_union) if solid_union > 0 else 0.0

    return VoxelIoUMetrics(
        voxel_size_m=vm,
        pred_surface_voxels=len(pred_surf),
        gt_surface_voxels=len(gt_surf),
        surface_intersection_voxels=surf_inter,
        surface_union_voxels=surf_union,
        surface_voxel_iou=round(surf_iou, 6) if surf_union else None,
        pred_solid_voxels=len(pred_solid),
        gt_solid_voxels=len(gt_solid),
        solid_intersection_voxels=solid_inter,
        solid_union_voxels=solid_union,
        solid_voxel_iou=round(solid_iou, 6) if solid_union else None,
        status=_mesh_status(len(pred_surf), len(gt_surf)),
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
            status=_mesh_status(len(pred_pts), len(gt_pts)),
            num_pred_samples=len(pred_pts), num_gt_samples=len(gt_pts),
            accuracy_mean_m=None,
            accuracy_rms_m=None,
            completeness_mean_m=None,
            completeness_rms_m=None,
            chamfer_l1_mean_m=None,
            chamfer_l1_sum_m=None,
            chamfer_l2_sq_m2=None,
            chamfer_rmse_m=None,
            precision_at_tau=0.0 if len(pred_pts) else None,
            recall_at_tau=0.0 if len(gt_pts) else None,
            f_score_at_tau=0.0 if len(pred_pts) or len(gt_pts) else None,
        )

    d_p2g = TriangleQuery(gt_vertices, gt_faces).closest_distances(pred_pts)
    d_g2p = TriangleQuery(pred_vertices, pred_faces).closest_distances(gt_pts)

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
        status="ok", num_pred_samples=len(pred_pts), num_gt_samples=len(gt_pts),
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
    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    min_ts: list[float] = []
    max_ts: list[float] = []
    for r in rays:
        d_vec, dist = r.direction_and_range
        t_free = dist - float(r.surface_margin_m)
        t_start = float(r.start_skip_m)
        if np.isfinite(t_free) and np.isfinite(t_start) and t_free > t_start + 1e-6:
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
            free_space_intrusion_rate=None,
            mean_intrusion_depth_m=None,
            mean_intrusion_depth_all_rays_m=None,
            max_intrusion_depth_m=None,
            num_surface_crossings=0, surface_crossing_rate=None, num_starts_inside=0,
            status="no_valid_rays",
        )

    mesh = TriangleQuery(pred_vertices, pred_faces)
    origins_arr, dirs_arr = np.vstack(origins), np.vstack(dirs)
    lower, upper = np.asarray(min_ts), np.asarray(max_ts)
    crossings, first_t = mesh.first_hit(origins_arr, dirs_arr, lower, upper)
    inside = mesh.contains(origins_arr + dirs_arr * lower[:, None])
    mask = inside | crossings
    depths = upper[mask] - np.where(inside, lower, first_t)[mask]
    n_intruded = int(mask.sum())
    return FreeSpaceIntrusionMetrics(
        num_rays=n_rays, num_valid_rays=n_valid, num_intruded_rays=n_intruded,
        free_space_intrusion_rate=round(n_intruded / n_valid, 6),
        mean_intrusion_depth_m=round(float(depths.mean()), 6) if n_intruded else None,
        mean_intrusion_depth_all_rays_m=round(float(depths.sum()) / n_valid, 6),
        max_intrusion_depth_m=round(float(depths.max()), 6) if n_intruded else 0.,
        status="ok" if len(mesh.faces) else "empty_prediction",
        num_surface_crossings=int(crossings.sum()), surface_crossing_rate=round(float(crossings.mean()), 6),
        num_starts_inside=int(inside.sum()),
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
            pc = np.empty((0, 3), dtype=np.uint8)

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
        elem_ratio = round(raw_pts / len(pv_clean), 3) if raw_pts and len(pv_clean) else None
        byte_ratio = round(raw_bytes / actual_bytes, 3) if raw_bytes and actual_bytes else None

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
            mesh_array_bytes=inferred_bytes,
            storage_source="mesh_arrays" if storage_bytes is None else "serialized_package",
            storage_mb=round(float(actual_bytes) / (1024.0 * 1024.0), 6),
            raw_point_bytes=raw_bytes,
            compression_ratio_elements=elem_ratio,
            compression_ratio_bytes=byte_ratio,
            stage_timings_s=timings,
        )
