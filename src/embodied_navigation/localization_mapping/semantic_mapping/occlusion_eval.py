"""Lightweight offline occlusion-reranking comparison for ADR-0005 validation.

Compares four visibility / occlusion strategies over identical causal-prefix
top-K candidates without GPU or simulator dependencies:

- ``patch_only`` (A): pure appearance score without geometric occlusion filtering.
- ``voxel_ray`` (B): 3D DDA voxel-occupancy ray traversal on causal prefix points.
- ``depth_reproj``: cheap strong baseline reprojecting ray samples into causal
  historical depth maps.
- ``mesh_first_hit`` (C): ``HybridSceneStore.raycast_first_hit`` Moller-Trumbore
  first-intersection check, emitting ``unknown`` on mesh holes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .core import validate_rigid_pose
from .hybrid_store import HybridSceneStore


@dataclass(frozen=True)
class CandidateOcclusionInput:
    """One candidate inside a query's top-K retrieval list."""

    candidate_id: str
    instance_id: str
    target_xyz_w: tuple[float, float, float]
    patch_score: float
    gt_visible: bool
    target_entity_id: str | None = None


@dataclass(frozen=True)
class OcclusionPairSample:
    """One frozen causal-prefix ``(query, viewpoint)`` evaluation pair."""

    sample_id: str
    query_timestamp_ns: int
    viewpoint_origin_w: tuple[float, float, float]
    gt_instance_id: str
    candidates: tuple[CandidateOcclusionInput, ...]


@dataclass(frozen=True)
class CausalDepthView:
    """Historical causal depth frame available prior to ``query_timestamp_ns``."""

    observation_id: str
    timestamp_ns: int
    T_world_body: np.ndarray
    depth_m: np.ndarray
    hfov_deg: float = 90.0
    camera_height_m: float = 0.88


@dataclass
class MethodEvalMetrics:
    method: str
    num_queries: int
    num_candidates: int
    recall_at_k: float
    visible_top1: float
    occluded_false_keep_rate: float
    visible_false_kill_rate: float
    unknown_rate: float
    mean_latency_ms: float
    p95_latency_ms: float


# ---------------------------------------------------------------------------
# Causal Voxel Raycast (Method B)
# ---------------------------------------------------------------------------


class CausalVoxelRaycaster:
    """Sparse 3D voxel occupancy raycaster built strictly from causal prefix points."""

    def __init__(self, points_world: np.ndarray, *, voxel_m: float = 0.10) -> None:
        self.voxel_m = max(0.02, float(voxel_m))
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            self.occupied: set[tuple[int, int, int]] = set()
        else:
            keys = np.floor(pts / self.voxel_m).astype(np.int64)
            self.occupied = {(int(r[0]), int(r[1]), int(r[2])) for r in np.unique(keys, axis=0).tolist()}

    def check_visibility(
        self,
        origin_w: Sequence[float],
        target_w: Sequence[float],
        *,
        target_margin_m: float = 0.30,
        start_skip_m: float = 0.15,
    ) -> str:
        if not self.occupied:
            return "unknown"
        orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
        tgt = np.asarray(target_w, dtype=np.float64).reshape(3)
        delta = tgt - orig
        dist = float(np.linalg.norm(delta))
        if dist <= float(start_skip_m):
            return "visible"
        direction = delta / dist
        max_check = max(0.0, dist - float(target_margin_m))
        step = 0.5 * self.voxel_m
        s = float(start_skip_m)
        while s < max_check:
            p = orig + s * direction
            key = (
                int(math.floor(p[0] / self.voxel_m)),
                int(math.floor(p[1] / self.voxel_m)),
                int(math.floor(p[2] / self.voxel_m)),
            )
            if key in self.occupied:
                return "occluded"
            s += step

        # Verify target neighborhood has some voxel support; otherwise unknown
        tkey = (
            int(math.floor(tgt[0] / self.voxel_m)),
            int(math.floor(tgt[1] / self.voxel_m)),
            int(math.floor(tgt[2] / self.voxel_m)),
        )
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    if (tkey[0] + dx, tkey[1] + dy, tkey[2] + dz) in self.occupied:
                        return "visible"
        return "unknown"


# ---------------------------------------------------------------------------
# Causal Depth-Map Reprojection (Cheap Strong Baseline)
# ---------------------------------------------------------------------------


def check_occlusion_depth_reprojection(
    origin_w: Sequence[float],
    target_w: Sequence[float],
    causal_views: Sequence[CausalDepthView],
    *,
    target_margin_m: float = 0.30,
    depth_margin_m: float = 0.18,
    sample_step_m: float = 0.25,
) -> str:
    """Check ray occlusion by reprojecting ray segments into causal historical depth frames."""
    if not causal_views:
        return "unknown"
    orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_w, dtype=np.float64).reshape(3)
    delta = tgt - orig
    dist = float(np.linalg.norm(delta))
    if dist <= 0.15:
        return "visible"
    direction = delta / dist
    max_check = max(0.20, dist - float(target_margin_m))
    s_vals = np.arange(0.25, max_check, max(0.08, float(sample_step_m)), dtype=np.float64)
    if len(s_vals) == 0:
        return "visible"
    ray_pts = orig[None, :] + s_vals[:, None] * direction[None, :]  # (M, 3)

    # Check both occluder evidence along the ray and direct target visibility
    saw_free = False
    for view in causal_views:
        arr = view.depth_m[:, :, 0] if view.depth_m.ndim == 3 else view.depth_m
        h, w = arr.shape[:2]
        if h < 2 or w < 2:
            continue
        T_wb = validate_rigid_pose(view.T_world_body)
        R_bw = T_wb[:3, :3].T
        t_bw = -(R_bw @ T_wb[:3, 3])
        fx = (0.5 * float(w)) / math.tan(math.radians(float(view.hfov_deg)) * 0.5)
        fy = fx
        cx, cy = 0.5 * float(w), 0.5 * float(h)

        # Project ray interior points into this historical camera view (robotics_zup: +x forward, +y left, +z up)
        pts_b = ray_pts @ R_bw.T + t_bw[None, :]
        x_b = pts_b[:, 0]
        in_front = x_b > 0.20
        if np.any(in_front):
            pb = pts_b[in_front]
            u = np.round(cx - pb[:, 1] * fx / pb[:, 0]).astype(np.int32)
            v = np.round(cy - (pb[:, 2] - float(view.camera_height_m)) * fy / pb[:, 0]).astype(np.int32)
            in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if np.any(in_img):
                d_meas = arr[v[in_img], u[in_img]]
                d_ray = pb[in_img, 0]
                valid = np.isfinite(d_meas) & (d_meas > 0.05)
                # If a causal depth pixel lies right ON a ray interior point (before target),
                # there is a real physical surface blocking the line of sight!
                if np.any(valid & (np.abs(d_meas - d_ray) <= float(depth_margin_m))):
                    return "occluded"
                if np.any(valid & (d_meas > d_ray + float(depth_margin_m))):
                    saw_free = True

        # Also check direct viewpoint-consistent target depth comparison when view origin is near origin_w
        if float(np.linalg.norm(T_wb[:3, 3] - orig)) <= 0.35:
            tgt_b = R_bw @ tgt + t_bw
            if tgt_b[0] > 0.25:
                ut = int(round(cx - tgt_b[1] * fx / tgt_b[0]))
                vt = int(round(cy - (tgt_b[2] - float(view.camera_height_m)) * fy / tgt_b[0]))
                if 0 <= ut < w and 0 <= vt < h:
                    dm = float(arr[vt, ut])
                    if math.isfinite(dm) and dm > 0.05:
                        if dm < float(tgt_b[0]) - float(target_margin_m):
                            return "occluded"
                        return "visible"

    return "visible" if saw_free else "unknown"


# ---------------------------------------------------------------------------
# Hybrid Mesh First-Hit Occlusion Check (Method C)
# ---------------------------------------------------------------------------


def check_occlusion_mesh_first_hit(
    origin_w: Sequence[float],
    target_w: Sequence[float],
    hybrid_store: HybridSceneStore,
    *,
    target_entity_id: str | None = None,
    target_margin_m: float = 0.30,
    min_range_m: float = 0.08,
) -> str:
    """Check visibility using ``HybridSceneStore.raycast_first_hit`` (``unknown`` on holes)."""
    orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_w, dtype=np.float64).reshape(3)
    delta = tgt - orig
    dist = float(np.linalg.norm(delta))
    if dist <= float(min_range_m):
        return "visible"
    hit = hybrid_store.raycast_first_hit(
        orig,
        delta / dist,
        max_range_m=dist + float(target_margin_m),
        min_range_m=min_range_m,
    )
    if hit is None:
        return "unknown"
    hit_dist = float(hit["distance_m"])
    if hit_dist < (dist - float(target_margin_m)) and (
        target_entity_id is None or hit["entity_id"] != target_entity_id
    ):
        return "occluded"
    return "visible"


# ---------------------------------------------------------------------------
# Benchmark Evaluator & ADR-0005 Gate Checker
# ---------------------------------------------------------------------------


def evaluate_occlusion_rerank_benchmark(
    samples: Sequence[OcclusionPairSample],
    *,
    voxel_raycaster: CausalVoxelRaycaster | None = None,
    causal_views: Sequence[CausalDepthView] = (),
    hybrid_store: HybridSceneStore | None = None,
    top_k: int = 20,
    target_margin_m: float = 0.30,
) -> dict[str, Any]:
    """Run A / B / depth_reproj / C on frozen ``(query, viewpoint)`` pairs and check ADR-0005 gates."""
    methods = ("patch_only", "voxel_ray", "depth_reproj", "mesh_first_hit")
    latencies: dict[str, list[float]] = {m: [] for m in methods}
    stats: dict[str, dict[str, int]] = {
        m: {
            "queries": 0,
            "recall_hits": 0,
            "vis_queries": 0,
            "vis_top1_hits": 0,
            "cand_total": 0,
            "occ_total": 0,
            "occ_kept": 0,
            "vis_total": 0,
            "vis_killed": 0,
            "unknown_cnt": 0,
        }
        for m in methods
    }

    for sample in samples:
        ranked_base = sorted(
            sample.candidates, key=lambda c: float(c.patch_score), reverse=True
        )[: max(1, int(top_k))]
        has_visible_gt = any(
            c.instance_id == sample.gt_instance_id and c.gt_visible for c in ranked_base
        )

        # Strictly enforce causal prefix on depth views per sample
        sample_views = [
            v for v in causal_views if int(v.timestamp_ns) <= int(sample.query_timestamp_ns)
        ]

        for m in methods:
            st = stats[m]
            st["queries"] += 1
            if has_visible_gt:
                st["vis_queries"] += 1

            t0 = time.perf_counter()
            surviving: list[CandidateOcclusionInput] = []
            for cand in ranked_base:
                st["cand_total"] += 1
                if m == "patch_only":
                    verdict = "visible"
                elif m == "voxel_ray":
                    verdict = (
                        voxel_raycaster.check_visibility(
                            sample.viewpoint_origin_w,
                            cand.target_xyz_w,
                            target_margin_m=target_margin_m,
                        )
                        if voxel_raycaster is not None
                        else "unknown"
                    )
                elif m == "depth_reproj":
                    verdict = check_occlusion_depth_reprojection(
                        sample.viewpoint_origin_w,
                        cand.target_xyz_w,
                        sample_views,
                        target_margin_m=target_margin_m,
                    )
                else:
                    verdict = (
                        check_occlusion_mesh_first_hit(
                            sample.viewpoint_origin_w,
                            cand.target_xyz_w,
                            hybrid_store,
                            target_entity_id=cand.target_entity_id,
                            target_margin_m=target_margin_m,
                        )
                        if hybrid_store is not None
                        else "unknown"
                    )

                if verdict == "unknown":
                    st["unknown_cnt"] += 1
                if cand.gt_visible:
                    st["vis_total"] += 1
                    if verdict == "occluded":
                        st["vis_killed"] += 1
                else:
                    st["occ_total"] += 1
                    if verdict != "occluded":
                        st["occ_kept"] += 1

                if verdict != "occluded":
                    surviving.append(cand)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies[m].append(dt_ms)

            if any(c.instance_id == sample.gt_instance_id for c in surviving):
                st["recall_hits"] += 1
            if has_visible_gt and surviving:
                top_cand = surviving[0]
                if top_cand.instance_id == sample.gt_instance_id and top_cand.gt_visible:
                    st["vis_top1_hits"] += 1

    metrics_by_method: dict[str, MethodEvalMetrics] = {}
    for m in methods:
        st = stats[m]
        lats = np.asarray(latencies[m], dtype=np.float64) if latencies[m] else np.zeros(1)
        metrics_by_method[m] = MethodEvalMetrics(
            method=m,
            num_queries=st["queries"],
            num_candidates=st["cand_total"],
            recall_at_k=round(st["recall_hits"] / max(1, st["queries"]), 4),
            visible_top1=round(st["vis_top1_hits"] / max(1, st["vis_queries"]), 4),
            occluded_false_keep_rate=round(st["occ_kept"] / max(1, st["occ_total"]), 4),
            visible_false_kill_rate=round(st["vis_killed"] / max(1, st["vis_total"]), 4),
            unknown_rate=round(st["unknown_cnt"] / max(1, st["cand_total"]), 4),
            mean_latency_ms=round(float(lats.mean()), 4),
            p95_latency_ms=round(float(np.percentile(lats, 95)), 4),
        )

    gate = check_adr0005_mesh_occlusion_gate(metrics_by_method)
    mesh_bytes = 0
    if hybrid_store is not None:
        for p in hybrid_store.planar_patches:
            mesh_bytes += p.vertices_anchor.nbytes + p.faces.nbytes
        for o in hybrid_store.objects:
            mesh_bytes += o.mesh_vertices_anchor.nbytes + o.mesh_faces.nbytes + o.mesh_colors_rgb.nbytes

    return {
        "schema": "embodied_navigation.occlusion_rerank_eval.v1",
        "num_samples": len(samples),
        "mesh_memory_bytes": int(mesh_bytes),
        "methods": {k: asdict(v) for k, v in metrics_by_method.items()},
        "adr0005_gate": gate,
    }


def check_adr0005_mesh_occlusion_gate(
    metrics_by_method: Mapping[str, MethodEvalMetrics],
) -> dict[str, Any]:
    """Evaluate ADR-0005 pre-registered acceptance gates for Method C vs cheap baselines."""
    c = metrics_by_method["mesh_first_hit"]
    cheap_candidates = [metrics_by_method["voxel_ray"], metrics_by_method["depth_reproj"]]
    strongest_cheap = max(cheap_candidates, key=lambda m: (m.visible_top1, -m.occluded_false_keep_rate))

    top1_gain_pp = (c.visible_top1 - strongest_cheap.visible_top1) * 100.0
    occ_rel_drop = (
        (strongest_cheap.occluded_false_keep_rate - c.occluded_false_keep_rate)
        / max(strongest_cheap.occluded_false_keep_rate, 1e-9)
    )
    vis_kill_delta_pp = (c.visible_false_kill_rate - strongest_cheap.visible_false_kill_rate) * 100.0

    passed = bool(
        top1_gain_pp >= 5.0
        and occ_rel_drop >= 0.25
        and vis_kill_delta_pp <= 2.0
        and c.p95_latency_ms <= 50.0
    )
    return {
        "enable_mesh_rerank": passed,
        "strongest_cheap_baseline": strongest_cheap.method,
        "top1_gain_pp": round(top1_gain_pp, 2),
        "occluded_false_keep_rel_drop": round(occ_rel_drop, 4),
        "visible_false_kill_delta_pp": round(vis_kill_delta_pp, 2),
        "p95_latency_ms": c.p95_latency_ms,
        "thresholds": {
            "min_top1_gain_pp": 5.0,
            "min_occluded_rel_drop": 0.25,
            "max_visible_false_kill_delta_pp": 2.0,
            "max_p95_latency_ms": 50.0,
        },
    }
