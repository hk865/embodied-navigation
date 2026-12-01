"""End-to-end pure-CPU smoke benchmark for offline causal 3D reconstruction."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

from ..causal_memory import CausalMemoryLedger
from ..hybrid_store import HybridSceneStore
from ..object_mesh_memory import (
    ObjectMeshConfig,
    TriangleMesh,
    compute_obb_xy,
)

_compute_obb_xy = compute_obb_xy
from ._common import (
    OFFLINE_RECON_MANIFEST_SCHEMA,
    _rot_z,
)
from .completion_align import (
    GravityLockedSurfaceAligner,
    Hunyuan3DCompletionBackend,
    ObjectPrototypeLibrary,
)
from .mesh_derivation import derive_connected_meshes_from_memory
from .pbr_colmap_export import (
    TwoDGSComparisonRunner,
    export_colmap_dataset,
    export_pbr_asset_bundle,
)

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
    from ..causal_memory import ImmutableObservation, InstanceObservationLink
    from ..offline_recon_eval import (
        FreeSpaceRay,
        OfflineReconEvaluator,
        raycast_triangles_moller_trumbore,
    )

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
            "nfev": align_1.nfev,
            "raycast_s": align_1.raycast_s,
            "scale_at_bounds": align_1.scale_at_bounds,
            "weak_directions": align_1.weak_directions,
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
