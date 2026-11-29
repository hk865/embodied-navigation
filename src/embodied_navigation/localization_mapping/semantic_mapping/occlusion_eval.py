"""Lightweight offline occlusion-reranking comparison for ADR-0005 validation.

Compares four visibility / occlusion strategies over identical causal-prefix
top-K candidates without GPU or simulator dependencies:

- ``patch_only`` (A): pure appearance score without geometric occlusion filtering.
- ``voxel_ray`` (B): true 3D DDA (Amanatides-Woo) voxel traversal on causal prefix points.
- ``depth_reproj``: cheap strong baseline reprojecting ray & target into causal
  historical depth maps.
- ``mesh_first_hit`` (C): ``HybridSceneStore.raycast_first_hit`` Moller-Trumbore
  first-intersection check, emitting ``unknown`` on mesh holes.

Strict causality: when a ``CausalOcclusionScene`` is supplied, both voxel maps
and hybrid meshes are rebuilt/cached strictly from points with
``point_timestamp_ns <= query_timestamp_ns`` (zero future geometry leakage).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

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


@dataclass(frozen=True)
class CausalOcclusionScene:
    """Timestamped point-cloud and depth-view bundle for strict causal prefix evaluation."""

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
        max_t = max(0.0, dist - float(target_margin_m))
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
                    return "occluded"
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
    """Check ray occlusion by reprojecting ray & target into causal historical depth frames."""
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
    ray_pts = orig[None, :] + s_vals[:, None] * direction[None, :] if len(s_vals) > 0 else np.empty((0, 3))

    target_seen_unoccluded = False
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
        if len(ray_pts) > 0:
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
        if float(np.linalg.norm(cam_eye_w - orig)) <= 0.35:
            tgt_b = R_bw @ tgt + t_bw
            if tgt_b[0] > 0.25:
                ut = int(round(cx - tgt_b[1] * fx / tgt_b[0]))
                vt = int(round(cy - (tgt_b[2] - float(view.camera_height_m)) * fy / tgt_b[0]))
                if 0 <= ut < w and 0 <= vt < h:
                    dm = float(arr[vt, ut])
                    if math.isfinite(dm) and dm > 0.05:
                        if dm < float(tgt_b[0]) - float(target_margin_m):
                            return "occluded"
                        target_seen_unoccluded = True

    return "visible" if target_seen_unoccluded else "unknown"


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


def evaluate_occlusion_rerank_benchmark(
    samples: Sequence[OcclusionPairSample],
    *,
    causal_scene: CausalOcclusionScene | None = None,
    voxel_raycaster: CausalVoxelRaycaster | None = None,
    causal_views: Sequence[CausalDepthView] = (),
    hybrid_store: HybridSceneStore | None = None,
    store_built_as_of_ns: int | None = None,
    top_k: int = 20,
    target_margin_m: float = 0.30,
) -> dict[str, Any]:
    """Run A / B / depth_reproj / C on frozen ``(query, viewpoint)`` pairs with strict causality."""
    if causal_scene is None and (voxel_raycaster is not None or hybrid_store is not None):
        if store_built_as_of_ns is None:
            raise ValueError(
                "store_built_as_of_ns is required when passing pre-built voxel_raycaster/hybrid_store "
                "to prevent future geometry leakage"
            )
        min_q_ts = min((int(s.query_timestamp_ns) for s in samples), default=0)
        if int(store_built_as_of_ns) > min_q_ts:
            raise ValueError(
                f"pre-built store timestamp {store_built_as_of_ns} exceeds earliest query {min_q_ts}"
            )

    prefix_cache: dict[int, tuple[CausalVoxelRaycaster, HybridSceneStore]] = {}
    views_pool = causal_scene.causal_views if causal_scene is not None else causal_views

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

    last_hybrid: HybridSceneStore | None = hybrid_store
    for sample in samples:
        t_q = int(sample.query_timestamp_ns)
        if causal_scene is not None:
            if t_q not in prefix_cache:
                prefix_cache[t_q] = _build_causal_prefix_stores(causal_scene, t_q)
            q_voxel_rc, q_hybrid = prefix_cache[t_q]
            last_hybrid = q_hybrid
        else:
            q_voxel_rc, q_hybrid = voxel_raycaster, hybrid_store

        ranked_base = sorted(
            sample.candidates, key=lambda c: float(c.patch_score), reverse=True
        )[: max(1, int(top_k))]
        has_visible_gt = any(
            c.instance_id == sample.gt_instance_id and c.gt_visible for c in ranked_base
        )

        # Strictly enforce causal prefix on depth views per sample
        sample_views = [v for v in views_pool if int(v.timestamp_ns) <= t_q]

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
                        q_voxel_rc.check_visibility(
                            sample.viewpoint_origin_w,
                            cand.target_xyz_w,
                            target_margin_m=target_margin_m,
                        )
                        if q_voxel_rc is not None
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
                            q_hybrid,
                            target_entity_id=cand.target_entity_id,
                            target_margin_m=target_margin_m,
                        )
                        if q_hybrid is not None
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
    if last_hybrid is not None:
        for p in last_hybrid.planar_patches:
            mesh_bytes += p.vertices_anchor.nbytes + p.faces.nbytes
        for o in last_hybrid.objects:
            mesh_bytes += o.mesh_vertices_anchor.nbytes + o.mesh_faces.nbytes + o.mesh_colors_rgb.nbytes

    out: dict[str, Any] = {
        "schema": "embodied_navigation.occlusion_rerank_eval.v1",
        "num_samples": len(samples),
        "mesh_memory_bytes": int(mesh_bytes),
        "methods": {k: asdict(v) for k, v in metrics_by_method.items()},
        "adr0005_gate": gate,
    }
    if last_hybrid is not None:
        out["hybrid_compression_stats"] = last_hybrid.compression_stats()
    return out


def check_adr0005_mesh_occlusion_gate(
    metrics_by_method: Mapping[str, MethodEvalMetrics],
) -> dict[str, Any]:
    """Evaluate ADR-0005 pre-registered acceptance gates for Method C vs cheap baselines."""
    c = metrics_by_method["mesh_first_hit"]
    cheap_candidates = [metrics_by_method["voxel_ray"], metrics_by_method["depth_reproj"]]
    strongest_cheap = max(cheap_candidates, key=lambda m: (m.visible_top1, -m.occluded_false_keep_rate))

    top1_gain_pp = (c.visible_top1 - strongest_cheap.visible_top1) * 100.0
    if strongest_cheap.occluded_false_keep_rate <= 1e-9:
        occ_rel_drop = 0.0 if c.occluded_false_keep_rate <= 1e-9 else -1.0
    else:
        occ_rel_drop = (
            strongest_cheap.occluded_false_keep_rate - c.occluded_false_keep_rate
        ) / strongest_cheap.occluded_false_keep_rate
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


# ---------------------------------------------------------------------------
# Offline Dataset Loading & Orchestration (invoked by thin CLI)
# ---------------------------------------------------------------------------


def load_occlusion_dataset(path: Path) -> tuple[list[OcclusionPairSample], CausalOcclusionScene]:
    """Load a frozen offline occlusion evaluation JSON into samples + causal scene."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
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


def build_smoke_occlusion_benchmark() -> tuple[list[OcclusionPairSample], CausalOcclusionScene]:
    """Deterministic two-room synthetic causal benchmark with consistent depth & future guard."""
    g = np.arange(-2.5, 2.51, 0.12)
    xx, yy = np.meshgrid(g, g)
    floor = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    ceil = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 2.8)])
    wy, wz = np.meshgrid(np.arange(-2.5, 2.51, 0.10), np.arange(0.15, 2.65, 0.10))
    wall = np.column_stack([np.zeros(wy.size), wy.ravel(), wz.ravel()])
    pts_past = np.vstack([floor, ceil, wall])

    # Future spurious blocker at x=-0.8 (ts=9_000_000) that must NEVER leak into t_q=2_000_000
    f_y, f_z = np.meshgrid(np.arange(-0.6, 0.61, 0.10), np.arange(0.1, 1.8, 0.10))
    pts_future = np.column_stack([np.full(f_y.size, -0.8), f_y.ravel(), f_z.ravel()])

    pts_w = np.vstack([pts_past, pts_future])
    pt_ts = np.concatenate(
        [
            np.full(len(pts_past), 1_000_000, dtype=np.int64),
            np.full(len(pts_future), 9_000_000, dtype=np.int64),
        ]
    )
    obs_ids = tuple(["obs_0"] * len(pts_past) + ["obs_future"] * len(pts_future))
    submap_ids = tuple(["submap_0"] * len(pts_w))
    poses = {
        "obs_0": np.eye(4, dtype=np.float64),
        "obs_future": np.eye(4, dtype=np.float64),
    }
    obs_ts = {"obs_0": 1_000_000, "obs_future": 9_000_000}

    # Camera at (-1.5, 0.0, 0.0) with eye height 0.88m facing +X toward dividing wall at x=0 (1.5m away)
    T_view = np.eye(4, dtype=np.float64)
    T_view[:3, 3] = [-1.5, 0.0, 0.0]
    depth = np.full((64, 64), 1.5, dtype=np.float32)  # exact wall range at x=0.0
    depth[24:40, 20:36] = 1.2  # visible foreground target at (-0.3, 0.1, 0.88) -> d=1.2m
    views = (
        CausalDepthView(
            observation_id="obs_0",
            timestamp_ns=1_000_000,
            T_world_body=T_view,
            depth_m=depth,
        ),
        CausalDepthView(
            observation_id="obs_future",
            timestamp_ns=9_000_000,
            T_world_body=T_view,
            depth_m=np.full((64, 64), 0.35, dtype=np.float32),
        ),
    )

    samples = [
        OcclusionPairSample(
            sample_id="smoke_wall_sep",
            query_timestamp_ns=2_000_000,
            viewpoint_origin_w=(-1.5, 0.0, 0.88),
            gt_instance_id="chair_near",
            candidates=(
                CandidateOcclusionInput(
                    candidate_id="c_behind_wall",
                    instance_id="chair_behind_wall",
                    target_xyz_w=(1.5, 0.0, 0.88),
                    patch_score=0.95,
                    gt_visible=False,
                ),
                CandidateOcclusionInput(
                    candidate_id="c_visible",
                    instance_id="chair_near",
                    target_xyz_w=(-0.3, 0.1, 0.88),
                    patch_score=0.82,
                    gt_visible=True,
                ),
            ),
        )
    ]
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
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output, report)
    return report
