"""Private semantic ground-truth scanner and geodesic evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from .geometry import hab_to_mem

# ---------------------------------------------------------------------------
# Private Semantic Ground-Truth Scanner (Strictly Hidden from Agent!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HabitatObjectGT:
    """Private ground-truth 3D surface points, centroid, and visible viewpoints of one HM3D object."""

    object_id: str
    category: str
    center_hab: tuple[float, float, float]
    center_mem: tuple[float, float, float]
    viewpoints_hab: tuple[tuple[float, float, float], ...]
    surface_points_mem: tuple[tuple[float, float, float], ...] = ()


def is_geodesic_target_reached(
    geo_to_vp_m: float,
    euc_to_obj_m: float,
    stop_radius_m: float,
    *,
    viewpoint_tol_m: float | None = None,
) -> bool:
    """True iff agent is both geodesically close to an unoccluded viewpoint AND within stop radius.

    Enforces two simultaneous invariants:
    1. ``euc_to_obj_m <= stop_radius_m`` — success zone never exceeds the promised stop radius.
    2. ``geo_to_vp_m <= vp_tol`` — strictly prevents through-wall Euclidean false positives.
    """
    r = float(stop_radius_m)
    vp_tol = min(1.0, r * 0.6) if viewpoint_tol_m is None else float(viewpoint_tol_m)
    return (
        math.isfinite(geo_to_vp_m)
        and math.isfinite(euc_to_obj_m)
        and geo_to_vp_m <= vp_tol
        and euc_to_obj_m <= r
    )


def compute_spl(success: bool, optimal_geo_m: float, traveled_m: float) -> float:
    """Compute honest Habitat SPL without cross-floor or zero-optimal inflation."""
    if not success or not math.isfinite(optimal_geo_m) or optimal_geo_m < 0.0:
        return 0.0
    tr = max(0.0, float(traveled_m))
    if optimal_geo_m <= 1e-6:
        return 1.0 if tr <= 1e-6 else 0.0
    return float(optimal_geo_m / max(optimal_geo_m, tr))


def _dedup_viewpoints(
    vps: Sequence[tuple[float, float, float]],
    *,
    min_spacing_m: float = 0.4,
    max_keep: int = 24,
) -> tuple[tuple[float, float, float], ...]:
    kept: list[tuple[float, float, float]] = []
    for vp in vps:
        if all(
            math.hypot(vp[0] - k[0], vp[2] - k[2]) >= min_spacing_m or abs(vp[1] - k[1]) >= 0.8
            for k in kept
        ):
            kept.append(vp)
            if len(kept) >= max_keep:
                break
    return tuple(kept)


def build_private_hm3d_gt(
    sim: Any,
    *,
    target_categories: Sequence[str],
    num_samples: int = 160,
    seed: int = 42,
    hfov_deg: float = 90.0,
    min_pixels: int = 180,
    max_view_dist_m: float = 3.5,
) -> dict[str, list[HabitatObjectGT]]:
    """Build private 3D object ground truth by sampling navigable viewpoints on GPU.

    Never exposed to the agent; used exclusively for computing honest NavMesh
    optimal geodesic length, OSR, SR, and SPL.
    """
    import quaternion

    sem = sim.semantic_scene
    id_to_cat: dict[int, tuple[str, str]] = {}
    target_set = {c.strip().lower() for c in target_categories}
    for obj in sem.objects:
        if obj is None or obj.category is None:
            continue
        cname = obj.category.name().strip().lower()
        if cname not in target_set:
            continue
        raw_sem_id = getattr(obj, "semantic_id", None)
        if isinstance(raw_sem_id, int) and not isinstance(raw_sem_id, bool):
            sem_int = raw_sem_id
        else:
            # Fallback for HM3D object IDs like "chair_149" -> numeric semantic id 149
            try:
                sem_int = int(str(obj.id).split("_")[-1])
            except ValueError:
                continue
        id_to_cat[sem_int] = (str(obj.id), cname)

    if not id_to_cat:
        return {}

    sim.pathfinder.seed(seed)
    saved_state = sim.agents[0].get_state()

    accum_pts: dict[int, list[np.ndarray]] = {}
    accum_surf_mem: dict[int, list[tuple[float, float, float]]] = {}
    accum_vps: dict[int, list[tuple[float, float, float]]] = {}

    # Sample navigable points and 4 cardinal yaw orientations per point
    for _ in range(num_samples):
        pt = np.asarray(sim.pathfinder.get_random_navigable_point(), dtype=np.float64)
        if not np.all(np.isfinite(pt)):
            continue
        for k_yaw in range(4):
            yaw = k_yaw * (math.pi * 0.5)
            st = sim.agents[0].get_state()
            st.position = pt.astype(np.float32)
            st.rotation = quaternion.from_rotation_vector([0.0, yaw, 0.0])
            sim.agents[0].set_state(st)
            obs = sim.get_sensor_observations()
            sem_img = obs["semantic_sensor"]
            depth_img = obs["depth_sensor"]
            h, w = depth_img.shape[:2]
            fx = (0.5 * w) / math.tan(math.radians(hfov_deg) * 0.5)
            # Agent forward in Habitat at yaw around +Y: (-sin(yaw), 0, -cos(yaw))
            # Right in Habitat: (cos(yaw), 0, -sin(yaw))
            fwd = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)], dtype=np.float64)
            right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float64)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            cam_pos = pt + np.array([0.0, 0.88, 0.0], dtype=np.float64)

            uniq, counts = np.unique(sem_img, return_counts=True)
            for uid, cnt in zip(uniq, counts):
                uid_i = int(uid)
                if uid_i not in id_to_cat or int(cnt) < min_pixels:
                    continue
                mask = (sem_img == uid_i) & np.isfinite(depth_img) & (depth_img >= 0.3) & (depth_img <= max_view_dist_m)
                if int(np.sum(mask)) < min_pixels:
                    continue
                ys, xs = np.nonzero(mask)
                # Subsample up to 40 pixels for accurate 3D surface & centroid
                step_s = max(1, len(ys) // 40)
                ys = ys[::step_s]
                xs = xs[::step_s]
                ds = depth_img[ys, xs].astype(np.float64)
                xc = (xs - 0.5 * w) * ds / fx
                yc = -(ys - 0.5 * h) * ds / fx
                pts_hab = (
                    cam_pos[None, :]
                    + ds[:, None] * fwd[None, :]
                    + xc[:, None] * right[None, :]
                    + yc[:, None] * up[None, :]
                )
                med_pt = np.median(pts_hab, axis=0)
                if float(np.linalg.norm(med_pt - cam_pos)) > float(max_view_dist_m):
                    continue
                dists_3d = np.linalg.norm(pts_hab - cam_pos[None, :], axis=1)
                accum_pts.setdefault(uid_i, []).append(med_pt)
                surf_bucket = accum_surf_mem.setdefault(uid_i, [])
                if len(surf_bucket) < 24:
                    in_range_pts = pts_hab[dists_3d <= float(max_view_dist_m)]
                    for sp in in_range_pts[:: max(1, len(in_range_pts) // 4)]:
                        sm = hab_to_mem(sp)
                        if all(
                            math.hypot(sm[0] - k[0], sm[1] - k[1]) >= 0.25 or abs(sm[2] - k[2]) >= 0.35
                            for k in surf_bucket
                        ):
                            surf_bucket.append(sm)
                            if len(surf_bucket) >= 24:
                                break
                accum_vps.setdefault(uid_i, []).append((float(pt[0]), float(pt[1]), float(pt[2])))

    sim.agents[0].set_state(saved_state)

    by_cat: dict[str, list[HabitatObjectGT]] = {}
    for uid_i, pts_list in accum_pts.items():
        oid, cname = id_to_cat[uid_i]
        center_hab = np.median(np.vstack(pts_list), axis=0)
        vps = _dedup_viewpoints(accum_vps.get(uid_i, []))
        if not vps:
            continue
        by_cat.setdefault(cname, []).append(
            HabitatObjectGT(
                object_id=oid,
                category=cname,
                center_hab=(float(center_hab[0]), float(center_hab[1]), float(center_hab[2])),
                center_mem=hab_to_mem(center_hab),
                viewpoints_hab=vps,
                surface_points_mem=tuple(accum_surf_mem.get(uid_i, [])),
            )
        )
    return by_cat
