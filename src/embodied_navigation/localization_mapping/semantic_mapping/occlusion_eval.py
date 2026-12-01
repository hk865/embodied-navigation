"""Lightweight offline occlusion-reranking comparison for ADR-0005 validation.

Compares four visibility / occlusion strategies over identical causal-prefix
top-K candidates without GPU or simulator dependencies:

- ``patch_only`` (A): pure appearance score without geometric occlusion filtering.
- ``voxel_ray`` (B): true 3D DDA (Amanatides-Woo) voxel traversal on causal prefix points.
- ``depth_reproj``: cheap strong baseline reprojecting ray & target into causal
  historical depth maps.
- ``mesh_first_hit`` (C): ``HybridSceneStore.raycast_first_hit`` Moller-Trumbore
  first-intersection check, emitting ``unknown`` on mesh holes.

Verified datasets resolve observation-local geometry against a published pose
snapshot per query. Legacy world-frame inputs are diagnostic only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

from embodied_navigation.localization_mapping.backend.keyframes import transform_points
from .occlusion_dataset import FrozenBenchmark
from .causal_memory import backproject_depth_16bit_to_points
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
    surface_points_w: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class OcclusionPairSample:
    """One frozen causal-prefix ``(query, viewpoint)`` evaluation pair."""

    sample_id: str
    query_timestamp_ns: int
    viewpoint_origin_w: tuple[float, float, float]
    gt_instance_id: str
    candidates: tuple[CandidateOcclusionInput, ...]
    as_of_ns: int | None = None
    scene_id: str = ""
    query_id: str = ""
    viewpoint_id: str = ""
    snapshot_id: str = ""


@dataclass(frozen=True)
class CausalDepthView:
    """Historical causal depth frame available prior to ``query_timestamp_ns``."""

    observation_id: str
    timestamp_ns: int
    T_world_body: np.ndarray
    depth_m: np.ndarray
    hfov_deg: float = 90.0
    camera_height_m: float = 0.88


@dataclass(frozen=True)
class CausalOcclusionScene:
    """Legacy world-frame bundle with unverified pose publication times."""

    points_world: np.ndarray
    point_timestamps_ns: np.ndarray
    observation_ids: tuple[str, ...]
    submap_ids: tuple[str, ...]
    obs_poses_world: Mapping[str, np.ndarray]
    obs_timestamps_ns: Mapping[str, int]
    causal_views: tuple[CausalDepthView, ...] = ()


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
    conditional_visible_top1: float = 0.0
    visible_recall_at_k: float = 0.0
    visible_query_denominator: int = 0
    visible_candidate_denominator: int = 0
    occluded_candidate_denominator: int = 0
    ray_coverage: float = 0.0
    blocked_ray_fraction_of_valid: float = 0.0
    surface_match_fraction_of_rays: float = 0.0
    cold_query_p95_ms: float | None = None
    warm_query_p95_ms: float | None = None


# ---------------------------------------------------------------------------
# Causal 3D DDA Voxel Raycast (Method B)
# ---------------------------------------------------------------------------


class CausalVoxelRaycaster:
    """Sparse 3D voxel occupancy raycaster using true Amanatides-Woo 3D DDA."""

    def __init__(self, points_world: np.ndarray, *, voxel_m: float = 0.10) -> None:
        self.voxel_m = max(0.02, float(voxel_m))
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            self.occupied: set[tuple[int, int, int]] = set()
        else:
            keys = np.floor(pts / self.voxel_m).astype(np.int64)
            self.occupied = {(int(r[0]), int(r[1]), int(r[2])) for r in np.unique(keys, axis=0).tolist()}

    def check_visibility(self, origin_w, target_w, **kwargs):
        return _verdict(self.ray_evidence(origin_w, target_w, **kwargs))

    def ray_evidence(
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
            return "unknown"
        direction = delta / dist
        max_t = dist + float(target_margin_m)
        if max_t > float(start_skip_m):
            p_start = orig + float(start_skip_m) * direction
            rem_t = max_t - float(start_skip_m)
            vm = self.voxel_m

            ix = int(math.floor(p_start[0] / vm))
            iy = int(math.floor(p_start[1] / vm))
            iz = int(math.floor(p_start[2] / vm))

            def _axis_dda(pos: float, idx: int, d_comp: float) -> tuple[int, float, float]:
                if abs(d_comp) <= 1e-12:
                    return 0, float("inf"), float("inf")
                step_i = 1 if d_comp > 0.0 else -1
                next_boundary = float(idx + (1 if d_comp > 0.0 else 0)) * vm
                t_max = max(0.0, (next_boundary - pos) / d_comp)
                t_delta = abs(vm / d_comp)
                return step_i, t_max, t_delta

            sx, t_max_x, t_dx = _axis_dda(p_start[0], ix, float(direction[0]))
            sy, t_max_y, t_dy = _axis_dda(p_start[1], iy, float(direction[1]))
            sz, t_max_z, t_dz = _axis_dda(p_start[2], iz, float(direction[2]))

            t_cur = 0.0
            max_iters = int(math.ceil(rem_t / vm) + 4) * 3
            for _ in range(max_iters):
                if (ix, iy, iz) in self.occupied:
                    return ("occluded" if t_cur + start_skip_m < dist - target_margin_m
                            else "surface_match")
                t_min = min(t_max_x, t_max_y, t_max_z)
                tol = 1e-12
                if t_max_x <= t_min + tol:
                    t_max_x += t_dx
                    ix += sx
                if t_max_y <= t_min + tol:
                    t_max_y += t_dy
                    iy += sy
                if t_max_z <= t_min + tol:
                    t_max_z += t_dz
                    iz += sz
                t_cur = t_min
                if t_cur >= rem_t:
                    break

        return "unknown"


# ---------------------------------------------------------------------------
# Causal Depth-Map Reprojection (Cheap Strong Baseline)
# ---------------------------------------------------------------------------


def _depth_ray(
    origin_w: Sequence[float],
    target_w: Sequence[float],
    causal_views: Sequence[CausalDepthView],
    *,
    target_margin_m: float = 0.30,
    depth_margin_m: float = 0.18,
    sample_step_m: float = 0.25,
) -> str:
    """Check ray occlusion by reprojecting ray & target into causal historical depth frames."""
    if not causal_views:
        return "unknown"
    orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_w, dtype=np.float64).reshape(3)
    delta = tgt - orig
    dist = float(np.linalg.norm(delta))
    if dist <= 0.15:
        return "unknown"
    direction = delta / dist
    max_check = dist - target_margin_m - depth_margin_m
    s_vals = np.arange(0.15 + depth_margin_m, max_check, max(0.08, float(sample_step_m)), dtype=np.float64)
    ray_pts = orig[None, :] + s_vals[:, None] * direction[None, :] if len(s_vals) > 0 else np.empty((0, 3))

    target_seen_unoccluded = None
    for view in causal_views:
        arr = view.depth_m[:, :, 0] if view.depth_m.ndim == 3 else view.depth_m
        h, w = arr.shape[:2]
        if h < 2 or w < 2:
            continue
        T_wb = validate_rigid_pose(view.T_world_body)
        R_bw = T_wb[:3, :3].T
        t_bw = -(R_bw @ T_wb[:3, 3])
        cam_eye_w = T_wb[:3, :3] @ np.array([0.0, 0.0, float(view.camera_height_m)], dtype=np.float64) + T_wb[:3, 3]
        fx = (0.5 * float(w)) / math.tan(math.radians(float(view.hfov_deg)) * 0.5)
        fy = fx
        cx, cy = 0.5 * float(w), 0.5 * float(h)

        # 1. Check ray interior samples for physical occluders observed by this causal frame
        coincident = np.linalg.norm(cam_eye_w - orig) <= 1e-6
        if not coincident and len(ray_pts) > 0:
            pts_b = ray_pts @ R_bw.T + t_bw[None, :]
            in_front = pts_b[:, 0] > 0.20
            if np.any(in_front):
                pb = pts_b[in_front]
                u = np.round(cx - pb[:, 1] * fx / pb[:, 0]).astype(np.int32)
                v = np.round(cy - (pb[:, 2] - float(view.camera_height_m)) * fy / pb[:, 0]).astype(np.int32)
                in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                if np.any(in_img):
                    d_meas = arr[v[in_img], u[in_img]]
                    d_ray = pb[in_img, 0]
                    valid = np.isfinite(d_meas) & (d_meas > 0.05)
                    if np.any(valid & (np.abs(d_meas - d_ray) <= float(depth_margin_m))):
                        return "occluded"

        # 2. Direct target check ONLY when historical camera eye matches query viewpoint orig
        if coincident:
            tgt_b = R_bw @ tgt + t_bw
            if tgt_b[0] > 0:
                ut = int(round(cx - tgt_b[1] * fx / tgt_b[0]))
                vt = int(round(cy - (tgt_b[2] - float(view.camera_height_m)) * fy / tgt_b[0]))
                if 0 <= ut < w and 0 <= vt < h:
                    dm = float(arr[vt, ut])
                    if math.isfinite(dm) and dm > 0.05:
                        measured_range = dm * dist / tgt_b[0]
                        if measured_range < 0.15:
                            continue
                        if measured_range < dist - target_margin_m:
                            return "occluded"
                        if abs(measured_range - dist) <= target_margin_m:
                            target_seen_unoccluded = "surface_match"
                        elif not target_seen_unoccluded:
                            target_seen_unoccluded = "visible_clear"

    return target_seen_unoccluded or "unknown"


# ---------------------------------------------------------------------------
# Hybrid Mesh First-Hit Occlusion Check (Method C)
# ---------------------------------------------------------------------------


def _mesh_ray(
    origin_w: Sequence[float],
    target_w: Sequence[float],
    hybrid_store: HybridSceneStore,
    *,
    target_entity_id: str | None = None,
    target_margin_m: float = 0.30,
    min_range_m: float = 0.15,
) -> str:
    """Check visibility using ``HybridSceneStore.raycast_first_hit`` (``unknown`` on holes)."""
    orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_w, dtype=np.float64).reshape(3)
    delta = tgt - orig
    dist = float(np.linalg.norm(delta))
    if dist <= float(min_range_m):
        return "unknown"
    hit = hybrid_store.raycast_first_hit(
        orig,
        delta / dist,
        max_range_m=dist + float(target_margin_m),
        min_range_m=min_range_m,
    )
    if hit is None:
        return "unknown"
    hit_dist = float(hit["distance_m"])
    # Entity ordinals may change between prefixes. All methods use range evidence.
    if hit_dist < dist - target_margin_m:
        return "occluded"
    return "surface_match"


def _verdict(evidence):
    return "visible_clear" if evidence == "surface_match" else evidence


def check_occlusion_depth_reprojection(origin_w, target_w, causal_views, **kwargs):
    return _verdict(_depth_ray(origin_w, target_w, causal_views, **kwargs))


def check_occlusion_mesh_first_hit(origin_w, target_w, hybrid_store, **kwargs):
    return _verdict(_mesh_ray(origin_w, target_w, hybrid_store, **kwargs))




# ---------------------------------------------------------------------------
# Benchmark Evaluator & ADR-0005 Gate Checker
# ---------------------------------------------------------------------------


def _build_causal_prefix_stores(
    scene: CausalOcclusionScene,
    as_of_ns: int,
) -> tuple[CausalVoxelRaycaster, HybridSceneStore]:
    cutoff = int(as_of_ns)
    pt_time_mask = scene.point_timestamps_ns <= cutoff
    if not np.any(pt_time_mask):
        return CausalVoxelRaycaster(np.empty((0, 3))), HybridSceneStore()

    cand_idx = np.where(pt_time_mask)[0].tolist()
    missing_ts = [
        oid
        for oid in {scene.observation_ids[i] for i in cand_idx}
        if oid not in scene.obs_timestamps_ns
    ]
    if missing_ts:
        raise ValueError(f"missing obs_timestamps_ns for observation(s): {sorted(missing_ts)[:5]}")

    sel_idx = [
        i for i in cand_idx if int(scene.obs_timestamps_ns[scene.observation_ids[i]]) <= cutoff
    ]
    if not sel_idx:
        return CausalVoxelRaycaster(np.empty((0, 3))), HybridSceneStore()

    pts = scene.points_world[sel_idx]
    obs_ids = [scene.observation_ids[i] for i in sel_idx]
    submap_ids = [scene.submap_ids[i] for i in sel_idx]
    poses = {
        oid: pose
        for oid, pose in scene.obs_poses_world.items()
        if oid in scene.obs_timestamps_ns and int(scene.obs_timestamps_ns[oid]) <= cutoff
    }
    hybrid = HybridSceneStore.build_from_point_observations(
        points_world=pts,
        observation_ids=obs_ids,
        submap_ids=submap_ids,
        obs_poses_world=poses,
    )
    voxel_rc = CausalVoxelRaycaster(pts, voxel_m=0.10)
    return voxel_rc, hybrid


def _frozen_prefix(benchmark, sample):
    prefix = benchmark.scenes[sample.scene_id].prefix(sample.snapshot_id, sample.as_of_ns)
    points, ids, submaps, poses, views = [], [], [], {}, []
    for oid, (obs, pose) in prefix.items():
        points.append(transform_points(pose, obs.points))
        ids.extend([oid] * len(obs.points))
        submaps.extend([obs.submap_id] * len(obs.points))
        poses[oid] = pose
        if obs.depth is not None:
            views.append(CausalDepthView(oid, obs.timestamp_ns, pose, obs.depth,
                                         obs.hfov_deg, obs.camera_height_m))
    pts = np.concatenate(points) if points else np.empty((0, 3))
    mesh = HybridSceneStore.build_from_point_observations(
        points_world=pts, observation_ids=ids, submap_ids=submaps, obs_poses_world=poses,
    ) if len(pts) else HybridSceneStore()
    return CausalVoxelRaycaster(pts), mesh, views


def _candidate_evidence(method, origin, cand, voxel, mesh, views, margin):
    targets = cand.surface_points_w or (cand.target_xyz_w,)
    rays = []
    for target in targets:
        # Absolute surface uncertainty plus 1% range-dependent uncertainty.
        tolerance = margin + 0.01 * float(np.linalg.norm(np.subtract(target, origin)))
        if method == "voxel_ray" and voxel is not None:
            ray = voxel.ray_evidence(origin, target, target_margin_m=tolerance)
        elif method == "depth_reproj":
            ray = _depth_ray(origin, target, views, target_margin_m=tolerance)
        elif method == "mesh_first_hit" and mesh is not None:
            ray = _mesh_ray(origin, target, mesh, target_margin_m=tolerance)
        else:
            ray = "unknown"
        rays.append(ray)
    valid = len(rays) - rays.count("unknown")
    blocked = rays.count("occluded")
    # Require half the projected samples to carry evidence and a supermajority
    # for suppression. Mixed evidence is retained without changing patch order.
    verdict = "unknown"
    if valid and valid * 2 >= len(rays):
        if blocked * 4 >= valid * 3:
            verdict = "occluded"
        elif (valid - blocked) * 4 >= valid * 3:
            verdict = "visible_clear"
    return verdict, len(rays), valid, blocked, rays.count("surface_match")


def _mesh_payload_bytes(store):
    if store is None:
        return 0
    return store.compression_stats()["geometry_array_bytes"]


def evaluate_occlusion_rerank_benchmark(
    samples: Sequence[OcclusionPairSample],
    *,
    causal_scene: CausalOcclusionScene | FrozenBenchmark | None = None,
    voxel_raycaster: CausalVoxelRaycaster | None = None,
    causal_views: Sequence[CausalDepthView] = (),
    hybrid_store: HybridSceneStore | None = None,
    store_built_as_of_ns: int | None = None,
    top_k: int = 20,
    target_margin_m: float = 0.30,
) -> dict[str, Any]:
    """Run A / B / depth_reproj / C on frozen ``(query, viewpoint)`` pairs with strict causality."""
    if top_k < 1 or not math.isfinite(target_margin_m) or target_margin_m < 0:
        raise ValueError("top_k must be positive and target_margin_m must be finite and nonnegative")
    if causal_scene is None and (voxel_raycaster is not None or hybrid_store is not None):
        if store_built_as_of_ns is None:
            raise ValueError(
                "store_built_as_of_ns is required when passing pre-built voxel_raycaster/hybrid_store "
                "to prevent future geometry leakage"
            )
        min_q_ts = min((int(s.query_timestamp_ns if s.as_of_ns is None else s.as_of_ns) for s in samples), default=0)
        if int(store_built_as_of_ns) > min_q_ts:
            raise ValueError(
                f"pre-built store timestamp {store_built_as_of_ns} exceeds earliest query {min_q_ts}"
            )

    verified = isinstance(causal_scene, FrozenBenchmark)
    frozen_samples = set(causal_scene.samples) if verified else set()
    views_pool = causal_scene.causal_views if isinstance(causal_scene, CausalOcclusionScene) else causal_views
    # Keep only the active prefix. Per-query cutoffs need no unbounded store cache.
    active_key = None
    build_latencies = []
    peak_payload = 0
    seen_pairs = {}
    valid_held_out_pairs = set()
    verified_holdout = verified
    methods = ("patch_only", "voxel_ray", "depth_reproj", "mesh_first_hit")
    latencies: dict[str, list[float]] = {m: [] for m in methods}
    cold_latencies = {m: [] for m in methods}
    warm_latencies = {m: [] for m in methods}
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
            "visible_recall_hits": 0,
            "rays": 0, "valid_rays": 0, "blocked_rays": 0, "surface_matches": 0,
        }
        for m in methods
    }

    last_hybrid: HybridSceneStore | None = hybrid_store
    for sample in samples:
        t_q = sample.query_timestamp_ns if sample.as_of_ns is None else sample.as_of_ns
        if t_q > sample.query_timestamp_ns:
            raise ValueError("as_of_ns exceeds query_timestamp_ns")
        if verified:
            if sample not in frozen_samples:
                raise ValueError("sample is not part of frozen dataset")
            pair = (sample.scene_id, sample.query_id, sample.viewpoint_id)
            payload = (sample.as_of_ns, sample.query_timestamp_ns, sample.snapshot_id,
                       sample.viewpoint_origin_w, sample.gt_instance_id, sample.candidates)
            if pair in seen_pairs:
                if seen_pairs[pair] != payload:
                    raise ValueError("conflicting duplicate query-viewpoint pair")
                continue
            seen_pairs[pair] = payload
            held_out = causal_scene.scenes[sample.scene_id].held_out
            verified_holdout = verified_holdout and held_out
        key = (sample.scene_id, sample.snapshot_id, t_q)
        cold_query = key != active_key
        if cold_query:
            start = time.perf_counter()
            if verified:
                q_voxel_rc, q_hybrid, sample_views = _frozen_prefix(causal_scene, sample)
                has_depth = any(np.any(np.isfinite(v.depth_m) & (v.depth_m > .05)) for v in sample_views)
            elif causal_scene is not None:
                q_voxel_rc, q_hybrid = _build_causal_prefix_stores(causal_scene, t_q)
                sample_views = [v for v in views_pool if v.timestamp_ns <= t_q and
                                causal_scene.obs_timestamps_ns.get(v.observation_id) == v.timestamp_ns]
            else:
                q_voxel_rc, q_hybrid = voxel_raycaster, hybrid_store
                cutoff = t_q if store_built_as_of_ns is None else min(t_q, store_built_as_of_ns)
                sample_views = [v for v in views_pool if v.timestamp_ns <= cutoff]
            build_latencies.append((time.perf_counter() - start) * 1000)
            peak_payload = max(peak_payload, _mesh_payload_bytes(q_hybrid))
            active_key = key
            last_hybrid = q_hybrid

        if verified:
            comparable = bool(has_depth and q_hybrid.raw_points_count and sample.candidates)
            verified_holdout = verified_holdout and comparable
            if held_out and comparable:
                valid_held_out_pairs.add(pair)

        ranked_base = sorted(
            sample.candidates, key=lambda c: float(c.patch_score), reverse=True
        )[: int(top_k)]
        has_visible_gt = any(
            c.instance_id == sample.gt_instance_id and c.gt_visible for c in ranked_base
        )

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
                    verdict = "keep"
                else:
                    verdict, rays, valid, blocked, matched = _candidate_evidence(
                        m, sample.viewpoint_origin_w, cand, q_voxel_rc, q_hybrid,
                        sample_views, target_margin_m,
                    )
                    st["rays"] += rays
                    st["valid_rays"] += valid
                    st["blocked_rays"] += blocked
                    st["surface_matches"] += matched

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
            (cold_latencies if cold_query else warm_latencies)[m].append(dt_ms)

            if any(c.instance_id == sample.gt_instance_id for c in surviving):
                st["recall_hits"] += 1
            if any(c.instance_id == sample.gt_instance_id and c.gt_visible for c in surviving):
                st["visible_recall_hits"] += 1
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
            recall_at_k=st["recall_hits"] / max(1, st["queries"]),
            visible_top1=st["vis_top1_hits"] / max(1, st["queries"]),
            conditional_visible_top1=st["vis_top1_hits"] / max(1, st["vis_queries"]),
            visible_recall_at_k=st["visible_recall_hits"] / max(1, st["queries"]),
            occluded_false_keep_rate=st["occ_kept"] / max(1, st["occ_total"]),
            visible_false_kill_rate=st["vis_killed"] / max(1, st["vis_total"]),
            unknown_rate=st["unknown_cnt"] / max(1, st["cand_total"]),
            mean_latency_ms=float(lats.mean()),
            p95_latency_ms=float(np.percentile(lats, 95)),
            cold_query_p95_ms=float(np.percentile(cold_latencies[m], 95)) if cold_latencies[m] else None,
            warm_query_p95_ms=float(np.percentile(warm_latencies[m], 95)) if warm_latencies[m] else None,
            visible_query_denominator=st["vis_queries"],
            visible_candidate_denominator=st["vis_total"],
            occluded_candidate_denominator=st["occ_total"],
            ray_coverage=st["valid_rays"] / max(1, st["rays"]),
            blocked_ray_fraction_of_valid=st["blocked_rays"] / max(1, st["valid_rays"]),
            surface_match_fraction_of_rays=st["surface_matches"] / max(1, st["rays"]),
        )

    if verified:
        declared_pairs = {(s.scene_id, s.query_id, s.viewpoint_id) for s in frozen_samples
                          if causal_scene.scenes[s.scene_id].held_out}
        verified_holdout = verified_holdout and declared_pairs == valid_held_out_pairs
    gate = check_adr0005_mesh_occlusion_gate(
        metrics_by_method, held_out_pairs=valid_held_out_pairs, verified_holdout=verified_holdout)
    out: dict[str, Any] = {
        "schema": "embodied_navigation.occlusion_rerank_eval.v2",
        "num_samples": len(samples),
        "num_evaluated_pairs": metrics_by_method["patch_only"].num_queries,
        "top_k": int(top_k),
        "base_target_margin_m": float(target_margin_m),
        "prefix_provenance": "verified" if verified else "unverified_world_geometry",
        "mesh_memory_bytes": peak_payload,
        "peak_mesh_payload_bytes": peak_payload,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "prefix_builds": len(build_latencies),
        "prefix_build_p95_ms": float(np.percentile(build_latencies, 95)) if build_latencies else 0.0,
        "methods": {k: asdict(v) for k, v in metrics_by_method.items()},
        "adr0005_gate": gate,
    }
    if last_hybrid is not None:
        out["hybrid_compression_stats"] = last_hybrid.compression_stats()
    return out


def check_adr0005_mesh_occlusion_gate(
    metrics_by_method: Mapping[str, MethodEvalMetrics],
    *, held_out_pairs: Sequence[tuple[str, str, str]] = (), verified_holdout: bool = False,
) -> dict[str, Any]:
    """Evaluate ADR-0005 pre-registered acceptance gates for Method C vs cheap baselines."""
    c = metrics_by_method["mesh_first_hit"]
    cheap_candidates = [metrics_by_method["voxel_ray"], metrics_by_method["depth_reproj"]]
    if "patch_only" in metrics_by_method:
        cheap_candidates.append(metrics_by_method["patch_only"])
    strongest_cheap = max(cheap_candidates, key=lambda m: (m.visible_top1, -m.occluded_false_keep_rate))

    top1_gain_pp = (c.visible_top1 - strongest_cheap.visible_top1) * 100.0
    if strongest_cheap.occluded_false_keep_rate == 0:
        occ_rel_drop = 0.0 if c.occluded_false_keep_rate == 0 else -1.0
    else:
        occ_rel_drop = (
            strongest_cheap.occluded_false_keep_rate - c.occluded_false_keep_rate
        ) / strongest_cheap.occluded_false_keep_rate
    vis_kill_delta_pp = (c.visible_false_kill_rate - strongest_cheap.visible_false_kill_rate) * 100.0

    passed = bool(
        c.visible_top1 >= strongest_cheap.visible_top1 + 0.05
        and occ_rel_drop >= 0.25
        and c.visible_false_kill_rate <= strongest_cheap.visible_false_kill_rate + 0.02
        and c.p95_latency_ms <= 50.0
    )
    unique_pairs = set(held_out_pairs)
    scenes = {pair[0] for pair in unique_pairs}
    denominators_valid = all(
        m.visible_query_denominator and m.visible_candidate_denominator and m.occluded_candidate_denominator
        for m in (c, *cheap_candidates)
    )
    eligible = bool(passed and verified_holdout and denominators_valid
                    and all(m.num_queries == len(unique_pairs) for m in (c, *cheap_candidates))
                    and len(unique_pairs) >= 120 and len(scenes) >= 3)
    return {
        "metrics_pass": passed,
        "eligible_for_enable": eligible,
        "enable_mesh_rerank": eligible,
        "valid_held_out_pairs": len(unique_pairs),
        "held_out_scenes": len(scenes),
        "denominators_valid": bool(denominators_valid),
        "strongest_cheap_baseline": strongest_cheap.method,
        "top1_gain_pp": round(top1_gain_pp, 2),
        "occluded_false_keep_rel_drop": round(occ_rel_drop, 4),
        "visible_false_kill_delta_pp": round(vis_kill_delta_pp, 2),
        "p95_latency_ms": c.p95_latency_ms,
        "thresholds": {
            "min_held_out_scenes": 3,
            "min_unique_pairs": 120,
            "min_top1_gain_pp": 5.0,
            "min_occluded_rel_drop": 0.25,
            "max_visible_false_kill_delta_pp": 2.0,
            "max_p95_latency_ms": 50.0,
        },
    }


# ---------------------------------------------------------------------------
# Offline Dataset Loading & Orchestration (invoked by thin CLI)
# ---------------------------------------------------------------------------


def load_occlusion_dataset(path: Path) -> tuple[list[OcclusionPairSample], CausalOcclusionScene | FrozenBenchmark]:
    """Load a frozen offline occlusion evaluation JSON into samples + causal scene."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema") == "embodied_navigation.occlusion_dataset.v2":
        benchmark = FrozenBenchmark.load(raw)
        return list(benchmark.samples), benchmark
    poses = {
        str(k): validate_rigid_pose(np.asarray(v, dtype=np.float64).reshape(4, 4))
        for k, v in raw["obs_poses_world"].items()
    }
    pts_w = np.asarray(raw["points_world"], dtype=np.float64).reshape(-1, 3)
    obs_ids = tuple(str(x) for x in raw["observation_ids"])
    submap_ids = tuple(str(x) for x in raw["submap_ids"])
    if "obs_timestamps_ns" not in raw or not isinstance(raw["obs_timestamps_ns"], Mapping):
        raise ValueError("dataset requires explicit obs_timestamps_ns mapping (fail-closed causality)")
    obs_ts = {str(k): int(v) for k, v in raw["obs_timestamps_ns"].items()}
    missing_obs = [oid for oid in poses if oid not in obs_ts]
    if missing_obs:
        raise ValueError(f"missing obs_timestamps_ns for obs_poses_world key(s): {sorted(missing_obs)[:5]}")
    if "point_timestamps_ns" in raw:
        pt_ts = np.asarray(raw["point_timestamps_ns"], dtype=np.int64)
        if len(pt_ts) != len(pts_w):
            raise ValueError("point_timestamps_ns length must match points_world")
    else:
        missing_pt_obs = [oid for oid in set(obs_ids) if oid not in obs_ts]
        if missing_pt_obs:
            raise ValueError(f"missing obs_timestamps_ns for point observation(s): {sorted(missing_pt_obs)[:5]}")
        pt_ts = np.asarray([obs_ts[oid] for oid in obs_ids], dtype=np.int64)

    views = tuple(
        CausalDepthView(
            observation_id=str(v["observation_id"]),
            timestamp_ns=int(v["timestamp_ns"]),
            T_world_body=np.asarray(v["T_world_body"], dtype=np.float64).reshape(4, 4),
            depth_m=np.asarray(v["depth_m"], dtype=np.float32),
            hfov_deg=float(v.get("hfov_deg", 90.0)),
            camera_height_m=float(v.get("camera_height_m", 0.88)),
        )
        for v in raw.get("causal_depth_views", [])
    )

    samples: list[OcclusionPairSample] = []
    for s in raw["samples"]:
        cands = tuple(
            CandidateOcclusionInput(
                candidate_id=str(c["candidate_id"]),
                instance_id=str(c["instance_id"]),
                target_xyz_w=tuple(float(x) for x in c["target_xyz_w"]),
                patch_score=float(c["patch_score"]),
                gt_visible=bool(c["gt_visible"]),
                target_entity_id=c.get("target_entity_id"),
            )
            for c in s["candidates"]
        )
        samples.append(
            OcclusionPairSample(
                sample_id=str(s["sample_id"]),
                as_of_ns=int(s.get("as_of_ns", s["query_timestamp_ns"])),
                query_timestamp_ns=int(s["query_timestamp_ns"]),
                viewpoint_origin_w=tuple(float(x) for x in s["viewpoint_origin_w"]),
                gt_instance_id=str(s["gt_instance_id"]),
                candidates=cands,
            )
        )
    scene = CausalOcclusionScene(
        points_world=pts_w,
        point_timestamps_ns=pt_ts,
        observation_ids=obs_ids,
        submap_ids=submap_ids,
        obs_poses_world=poses,
        obs_timestamps_ns=obs_ts,
        causal_views=views,
    )
    return samples, scene


def build_smoke_occlusion_benchmark() -> tuple[list[OcclusionPairSample], FrozenBenchmark]:
    """Construct paired local point clouds and axial depth from the same pixels."""
    pose = np.eye(4)
    pose[0, 3] = -1.5
    depth = np.full((64, 64), 1.5)
    depth[24:40, 20:36] = 1.2
    observations = {}
    for oid, stamp, image in (("past", 1, depth), ("future", 9, np.full_like(depth, .35))):
        local = backproject_depth_16bit_to_points(image, stride=1)
        observations[oid] = {
            "timestamp_ns": stamp, "available_ns": stamp, "submap_id": "room",
            "points_local": local.reshape(-1, 3),
            "calibration": {"calibration_id": "body_cam", "model": "body_forward_axial_depth_m",
                            "width": 64, "height": 64, "hfov_deg": 90, "camera_height_m": .88},
            "depth_view": {"observation_id": oid, "timestamp_ns": stamp,
                           "calibration_id": "body_cam", "depth_m": image},
        }
    scene = {"split": "smoke", "observations": observations,
             "pose_snapshots": {"start": {"published_ns": 1, "obs_poses_world": {"past": pose}},
                                "later": {"published_ns": 9, "obs_poses_world": {"past": pose, "future": pose}}}}
    candidates = []
    for name, x, y, score, visible in (("far", 3., 0., .95, False), ("near", 1.2, .1, .82, True)):
        candidates.append({
            "candidate_id": name, "instance_id": name, "source_observation_id": "past",
            "feature_available_ns": 1, "geometry_available_ns": 1,
            "target_surface_points_local": [(x, y+dy, .88+dz) for dy, dz in
                                            ((0., 0.), (-.04, 0.), (.04, 0.), (0., -.04), (0., .04))],
            "patch_score": score, "gt_visible": visible,
        })
    sample = {"sample_id": "smoke_wall", "query_id": "chair", "scene_id": "room",
              "query_timestamp_ns": 2, "as_of_ns": 2, "pose_snapshot_id": "start",
              "viewpoint_observation_id": "past", "viewpoint_origin_local": (0., 0., .88),
              "gt_instance_id": "near", "candidates": candidates}
    benchmark = FrozenBenchmark.load({"scenes": {"room": scene}, "samples": [sample]})
    return list(benchmark.samples), benchmark


def run_occlusion_eval(
    *,
    dataset: Path | None = None,
    output: Path | None = None,
    smoke: bool = False,
    top_k: int = 20,
) -> dict[str, Any]:
    """Run offline occlusion comparison on a frozen dataset or synthetic smoke benchmark."""
    if dataset is not None:
        samples, scene = load_occlusion_dataset(dataset)
    elif smoke:
        samples, scene = build_smoke_occlusion_benchmark()
    else:
        raise ValueError("Specify --dataset <json> or --smoke")

    report = evaluate_occlusion_rerank_benchmark(
        samples,
        causal_scene=scene,
        top_k=top_k,
    )
    if dataset is not None:
        report["dataset_file_bytes"] = Path(dataset).stat().st_size
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output, report)
    return report
