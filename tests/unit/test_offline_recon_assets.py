"""Pure-CPU unit tests for offline 3D connected mesh derivation, completion, PBR/COLMAP export, and eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.geometry import quaternion_matrix
from embodied_navigation.localization_mapping.backend.pose_graph import invert
from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger,
    DerivedMeshScene,
    DetailPointResidual,
    FreeSpaceRay,
    GravityLockedSurfaceAligner,
    Hunyuan3DCompletionBackend,
    HybridObjectRecord,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    ObjectPrototypeLibrary,
    OfflineReconEvaluator,
    TwoDGSComparisonRunner,
    clean_and_orient_mesh,
    compute_chamfer_metrics,
    compute_free_space_intrusion,
    compute_voxel_iou,
    derive_connected_meshes_from_memory,
    export_colmap_dataset,
    export_pbr_asset_bundle,
    raycast_triangles_moller_trumbore,
    run_offline_recon_smoke,
    save_depth_16bit_png,
    write_obj_and_mtl,
)
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import (
    ObjectMeshConfig,
    TriangleMesh,
)


def _se3(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = list(xyz)
    return T


def _unit_cube_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extent: tuple[float, float, float] = (1.0, 1.0, 1.0),
    yaw_rad: float = 0.0,
) -> TriangleMesh:
    hx, hy, hz = 0.5 * extent[0], 0.5 * extent[1], 0.5 * extent[2]
    local_v = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    verts = local_v @ Rz.T + np.asarray(center, dtype=np.float64)[None, :]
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
    cols = np.tile(np.array([150, 110, 80], dtype=np.uint8), (8, 1))
    return TriangleMesh(vertices=verts, faces=faces, colors_rgb=cols)


def _sample_box_points(
    center: tuple[float, float, float],
    extent: tuple[float, float, float],
    step: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    lx, ly, lz = extent
    xs = np.arange(-lx / 2, lx / 2 + 1e-6, step)
    ys = np.arange(-ly / 2, ly / 2 + 1e-6, step)
    zs = np.arange(-lz / 2, lz / 2 + 1e-6, step)
    pts, nrms = [], []
    yy, zz = np.meshgrid(ys, zs)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([np.full(yy.size, cx + sgn * lx / 2), cy + yy.ravel(), cz + zz.ravel()]))
        nrms.append(np.tile(np.array([sgn, 0.0, 0.0]), (yy.size, 1)))
    xx, zz = np.meshgrid(xs, zs)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([cx + xx.ravel(), np.full(xx.size, cy + sgn * ly / 2), cz + zz.ravel()]))
        nrms.append(np.tile(np.array([0.0, sgn, 0.0]), (xx.size, 1)))
    xx, yy = np.meshgrid(xs, ys)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([cx + xx.ravel(), cy + yy.ravel(), np.full(xx.size, cz + sgn * lz / 2)]))
        nrms.append(np.tile(np.array([0.0, 0.0, sgn]), (xx.size, 1)))
    return np.vstack(pts), np.vstack(nrms)


class TestMeshCleanupAndCausalDerivation(unittest.TestCase):
    def test_clean_and_orient_welds_prunes_noise_and_fixes_inverted_winding(self) -> None:
        cube = _unit_cube_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        # Duplicate every vertex across faces + invert every other face + add degenerate & 2-tri noise
        split_v = cube.vertices[cube.faces.reshape(-1)]
        split_c = cube.colors_rgb[cube.faces.reshape(-1)]
        split_f = np.arange(len(split_v), dtype=np.int32).reshape(-1, 3)
        # Flip all faces inside-out + add degenerate + duplicate + isolated 2-tri noise
        split_f = split_f[:, [0, 2, 1]]
        noise_v = np.array(
            [
                [5.0, 5.0, 5.0], [5.1, 5.0, 5.0], [5.0, 5.1, 5.0], [5.1, 5.1, 5.0],
                [6.0, 6.0, 6.0],
            ],
            dtype=np.float64,
        )
        noise_c = np.full((5, 3), 200, dtype=np.uint8)
        base = len(split_v)
        extra_f = np.array(
            [
                [0, 0, 1],  # degenerate
                split_f[0],  # duplicate after welding
                [base + 0, base + 1, base + 2],
                [base + 1, base + 3, base + 2],
            ],
            dtype=np.int32,
        )
        all_v = np.vstack([split_v, noise_v])
        all_c = np.vstack([split_c, noise_c])
        all_f = np.vstack([split_f, extra_f])

        cleaned, v_nrm, stats = clean_and_orient_mesh(
            all_v, all_f, all_c, weld_tol_m=1e-4, min_component_triangles=4
        )
        self.assertEqual(cleaned.num_vertices, 8)
        self.assertEqual(cleaned.num_faces, 12)
        self.assertEqual(stats.num_components_before, 2)
        self.assertEqual(stats.num_components_kept, 1)
        self.assertGreaterEqual(stats.removed_degenerate_faces, 1)
        self.assertGreaterEqual(stats.removed_duplicate_faces, 1)
        # Positive signed volume confirms outward winding
        v0 = cleaned.vertices[cleaned.faces[:, 0]]
        v1 = cleaned.vertices[cleaned.faces[:, 1]]
        v2 = cleaned.vertices[cleaned.faces[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        self.assertGreater(signed_vol, 0.99)
        self.assertEqual(v_nrm.shape, (8, 3))
        # Vertex normals point outward (dot with position > 0)
        self.assertTrue(np.all(np.einsum("ij,ij->i", v_nrm, cleaned.vertices) > 0.0))

        with tempfile.TemporaryDirectory() as tmp:
            obj_p, mtl_p = write_obj_and_mtl(Path(tmp) / "cube.obj", cleaned, normals=v_nrm)
            self.assertTrue(obj_p.is_file() and mtl_p.is_file())
            self.assertIn("mtllib cube.mtl", obj_p.read_text(encoding="utf-8"))

    def test_causal_prefix_blocks_future_leakage_and_reprojects_in_o1(self) -> None:
        ledger = CausalMemoryLedger()
        T_sm_rev0 = _se3((0.0, 0.0, 0.0), 0.0)
        T_sm_rev1 = _se3((1.2, -0.4, 0.0), math.pi / 6.0)
        ledger.publish_submap_pose("sm_A", 0, T_sm_rev0, published_ns=0, source="odom")
        ledger.publish_submap_pose("sm_A", 1, T_sm_rev1, published_ns=400, source="slam_loop")

        obs1 = ImmutableObservation("obs_1", 100, "cam:1", "sm_A", T_submap_obs=_se3((0.0, 0.0, 0.0)))
        obs_future = ImmutableObservation("obs_future", 500, "cam:2", "sm_A", T_submap_obs=_se3((4.0, 0.0, 0.0)))
        ledger.record_observation(obs1)
        ledger.record_observation(obs_future)

        k1, _ = ledger.attach_appearance_embedding(
            "obs_1", "cam:1", "siglip", [0.8, 0.6, 0.0], produced_ns=150, crop_id="c1", source_label="chair"
        )
        k_late_app, _ = ledger.attach_appearance_embedding(
            "obs_1", "cam:1", "siglip", [0.0, 0.0, 1.0], produced_ns=450, crop_id="c_late", source_label="table"
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id="l1",
                instance_id="chair_1",
                observation_id="obs_1",
                frame_id="cam:1",
                timestamp_ns=100,
                learned_ns=180,
                local_center_xyz=(2.0, 0.0, 0.45),
                local_extent_xyz=(0.6, 0.6, 0.9),
                label="chair",
                confidence=0.9,
                feature_model_ver="siglip",
                appearance_key=k1,
            )
        )
        # Late vision update at learned_ns=460 must be invisible at as_of_ns=300
        ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id="l_future",
                instance_id="chair_future",
                observation_id="obs_1",
                frame_id="cam:1",
                timestamp_ns=100,
                learned_ns=460,
                local_center_xyz=(2.0, 0.0, 0.45),
                local_extent_xyz=(0.6, 0.6, 0.9),
                label="future_table",
                confidence=0.99,
                feature_model_ver="siglip",
                appearance_key=k_late_app,
            )
        )

        # Build store containing BOTH past object and a future-contaminated object + residual-only object
        pts1, nrm1 = _sample_box_points((2.0, 0.0, 0.45), (0.6, 0.6, 0.9), step=0.06)
        pts_fut, nrm_fut = _sample_box_points((6.0, 0.0, 0.45), (0.8, 0.8, 0.8), step=0.06)
        store = HybridSceneStore.build_from_point_observations(
            points_world=np.vstack([pts1, pts_fut]),
            observation_ids=["obs_1"] * len(pts1) + ["obs_future"] * len(pts_fut),
            submap_ids=["sm_A"] * (len(pts1) + len(pts_fut)),
            obs_poses_world={"obs_1": _se3((0.0, 0.0, 0.0)), "obs_future": _se3((4.0, 0.0, 0.0))},
            normals_world=np.vstack([nrm1, nrm_fut]),
            pose_revision=0,
            config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=15, mesh_voxel_m=0.05),
        )
        # Inject a residual-only object anchored at obs_1
        res_pts, _ = _sample_box_points((1.5, 1.5, 0.3), (0.4, 0.4, 0.5), step=0.05)
        store.detail_residuals["res_obj_res"] = DetailPointResidual(
            residual_id="res_obj_res",
            parent_entity_id="obj_res",
            submap_id="sm_A",
            anchor_observation_id="obs_1",
            points_anchor=res_pts,
            mean_residual_m=0.0,
            source_observation_ids=("obs_1",),
            pose_revision=0,
        )
        store.objects.append(
            HybridObjectRecord(
                object_id="obj_res",
                geometric_category="box_or_small_fixture",
                submap_id="sm_A",
                anchor_observation_id="obs_1",
                mesh_vertices_anchor=np.empty((0, 3), dtype=np.float64),
                mesh_faces=np.empty((0, 3), dtype=np.int32),
                mesh_colors_rgb=np.empty((0, 3), dtype=np.uint8),
                center_anchor_xyz=(1.5, 1.5, 0.3),
                center_world_xyz=(1.5, 1.5, 0.3),
                obb_extent_lwh_m=(0.4, 0.4, 0.5),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.05,
                point_count=len(res_pts),
                residual_id="res_obj_res",
                observation_ids=("obs_1",),
            )
        )

        # Query causal prefix at as_of_ns=300, pose_revision=0
        scene = derive_connected_meshes_from_memory(ledger, store, as_of_ns=300, pose_revision=0)
        self.assertNotIn("obs_future", scene.anchor_poses_world)
        objs = scene.object_entities()
        # Future object (center ~6.0) excluded, chair + residual object included
        self.assertEqual(len(objs), 2)
        for ent in objs:
            self.assertLess(ent.center_world_xyz[0], 4.0)
            self.assertNotEqual(ent.semantic_label, "future_table")
        chair_ent = next(e for e in objs if abs(e.center_world_xyz[0] - 2.0) < 0.3)
        self.assertEqual(chair_ent.semantic_label, "chair")
        self.assertEqual(chair_ent.pose_revision, 0)

        # O(1) loop-closure rigid reprojection to pose_revision=1 (zero voxel rebuilds!)
        rebuilds_before = scene.voxel_rebuild_count
        old_center = np.array(chair_ent.center_world_xyz)
        moved = scene.reproject_from_ledger(ledger, as_of_ns=450, pose_revision=1)
        self.assertEqual(moved, len(scene.entities))
        self.assertEqual(scene.voxel_rebuild_count, rebuilds_before)
        self.assertEqual(chair_ent.pose_revision, 1)
        expected_new_center = (T_sm_rev1[:3, :3] @ old_center) + T_sm_rev1[:3, 3]
        self.assertTrue(np.allclose(chair_ent.center_world_xyz, expected_new_center, atol=1e-4))

        # Applying a world-frame completed mesh stores it in anchor-local frame so subsequent reprojection moves it rigidly
        completed_world = _unit_cube_mesh(tuple(expected_new_center.tolist()), (0.6, 0.6, 0.9))
        scene.apply_world_mesh_completion(
            chair_ent.entity_id,
            completed_world,
            reused_prototype_id="proto_c1",
            completion_mode="prototype_reuse",
        )
        T_sm_rev2 = _se3((2.0, 1.0, 0.0), 0.0)
        ledger.publish_submap_pose("sm_A", 2, T_sm_rev2, published_ns=480, source="slam_loop")
        scene.reproject_from_ledger(ledger, as_of_ns=490, pose_revision=2)
        self.assertEqual(chair_ent.pose_revision, 2)
        self.assertEqual(chair_ent.reused_prototype_id, "proto_c1")
        # Since obs_1 T_submap_obs == I, shift from rev1 to rev2 moves world vertices by T_sm_rev2 @ inv(T_sm_rev1)
        delta_T = T_sm_rev2 @ invert(T_sm_rev1)
        expected_rev2_center = (delta_T[:3, :3] @ expected_new_center) + delta_T[:3, 3]
        self.assertTrue(np.allclose(chair_ent.center_world_xyz, expected_rev2_center, atol=1e-4))

    def test_multi_submap_higher_store_revision_rejected_and_colmap_robotics_zup(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("sm_A", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger.publish_submap_pose("sm_B", 0, _se3((2.0, 0.0, 0.0)), published_ns=0)
        ledger.publish_submap_pose("sm_B", 1, _se3((2.5, 0.0, 0.0)), published_ns=100)
        ledger.record_observation(ImmutableObservation("oA", 10, "cam:1", "sm_A"))
        ledger.record_observation(ImmutableObservation("oB", 20, "cam:2", "sm_B"))

        pts, nrm = _sample_box_points((1.0, 0.0, 0.4), (0.6, 0.6, 0.8), step=0.08)
        obs_ids = ["oA"] * (len(pts) // 2) + ["oB"] * (len(pts) - len(pts) // 2)
        sub_ids = ["sm_A"] * (len(pts) // 2) + ["sm_B"] * (len(pts) - len(pts) // 2)
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            observation_ids=obs_ids,
            submap_ids=sub_ids,
            obs_poses_world={"oA": _se3((0.0, 0.0, 0.0)), "oB": _se3((2.5, 0.0, 0.0))},
            normals_world=nrm,
            pose_revision=1,
            config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=10, mesh_voxel_m=0.06),
        )
        with self.assertRaises(ValueError):
            derive_connected_meshes_from_memory(ledger, store, as_of_ns=200, pose_revision=0)

        # Verify robotics_zup COLMAP export matches backproject_depth_16bit_to_points
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            root = Path(tmp)
            depth = np.full((32, 32), 2.5, dtype=np.float32)
            save_depth_16bit_png(root / "dA.png", depth)
            Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(root / "rgbA.png")
            ledger2 = CausalMemoryLedger()
            ledger2.publish_submap_pose("sm_0", 0, _se3((1.0, 2.0, 0.0), 0.3), published_ns=0)
            ledger2.record_observation(
                ImmutableObservation(
                    "obs_zup",
                    50,
                    "cam:zup",
                    "sm_0",
                    rgb_ref="rgbA.png",
                    depth_16bit_png_ref="dA.png",
                    T_submap_obs=_se3((0.0, 0.0, 0.0), 0.0),
                )
            )
            info = export_colmap_dataset(
                ledger2,
                root / "colmap_zup",
                as_of_ns=100,
                pose_revision=0,
                convention="robotics_zup",
                width=32,
                height=32,
                hfov_deg=90.0,
                camera_height_m=0.88,
                base_dir=root,
                copy_images=True,
                depth_stride=8,
            )
            self.assertEqual(info["num_images"], 1)
            self.assertGreater(info["num_points3d"], 0)
            img_lines = [
                ln for ln in (root / "colmap_zup/sparse/0/images.txt").read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ]
            parts = img_lines[0].split()
            qw, qx, qy, qz = [float(x) for x in parts[1:5]]
            t_cw = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
            R_cw = quaternion_matrix(qw, qx, qy, qz)
            cam_world = -(R_cw.T @ t_cw)
            # Camera eye in robotics_zup is at body origin + (0, 0, 0.88)
            self.assertTrue(np.allclose(cam_world, [1.0, 2.0, 0.88], atol=1e-6))


class TestPrototypeCompletionAndGravityAligner(unittest.TestCase):
    def test_prototype_dedup_hunyuan_serial_budget_and_roundtrip(self) -> None:
        # VRAM > 14 GB or non-serial must fail fast
        with self.assertRaises(ValueError):
            Hunyuan3DCompletionBackend(mode="cpu_fallback", vram_budget_gb=15.0)
        with self.assertRaises(ValueError):
            Hunyuan3DCompletionBackend(mode="cpu_fallback", vram_budget_gb=12.0, serial_only=False)

        backend = Hunyuan3DCompletionBackend(mode="cpu_fallback", vram_budget_gb=12.0, serial_only=True)
        self.assertEqual(backend.execution_protocol()["vram_limit_gb"], 14.0)
        self.assertIn("2dgs", backend.execution_protocol()["forbid_concurrent_gpu_jobs"])

        pts, _ = _sample_box_points((2.0, 0.0, 0.45), (0.60, 0.55, 0.90), step=0.06)
        front_pts = pts[pts[:, 0] <= 2.02]
        comp = backend.complete(
            observed_points_world=front_pts,
            expected_extent_lwh_m=(0.60, 0.55, 0.90),
            camera_origin_world=(0.4, 0.0, 0.88),
        )
        self.assertGreater(comp.canonical_mesh.num_faces, 0)
        self.assertEqual(backend.call_count, 1)

        lib = ObjectPrototypeLibrary(visual_sim_threshold=0.88, max_aspect_ratio_diff=0.25)
        lib.register_prototype(
            prototype_id="proto_chair_01",
            label="chair",
            feature_vector=[0.8, 0.5, 0.3, 0.1],
            extent_lwh_m=(0.60, 0.55, 0.90),
            mesh=comp.canonical_mesh,
            completion_backend=comp.backend_name,
            source_observation_id="obs_1",
        )
        # Second similar chair reuses prototype (zero extra completion calls)
        hit = lib.match_prototype(
            feature_vector=[0.79, 0.51, 0.29, 0.12],
            extent_lwh_m=(0.64, 0.58, 0.95),
            label="chair",
        )
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.prototype.prototype_id, "proto_chair_01")
        inst_mesh = lib.instantiate_prototype(hit.prototype.prototype_id, target_extent_lwh_m=(0.64, 0.58, 0.95))
        self.assertEqual(inst_mesh.num_faces, comp.canonical_mesh.num_faces)
        self.assertEqual(backend.call_count, 1)

        # Dissimilar label or aspect ratio misses
        self.assertIsNone(
            lib.match_prototype(feature_vector=[0.8, 0.5, 0.3, 0.1], extent_lwh_m=(2.0, 0.5, 0.4), label="chair")
        )
        self.assertIsNone(
            lib.match_prototype(feature_vector=[0.8, 0.5, 0.3, 0.1], extent_lwh_m=(0.6, 0.55, 0.9), label="table")
        )

        with tempfile.TemporaryDirectory() as tmp:
            lib.save(tmp)
            reloaded = ObjectPrototypeLibrary.load(tmp)
            self.assertEqual(len(reloaded), 1)
            self.assertIsNotNone(
                reloaded.match_prototype(
                    feature_vector=[0.8, 0.5, 0.3, 0.1], extent_lwh_m=(0.6, 0.55, 0.9), label="chair"
                )
            )

            # External CLI adapter test via mocked subprocess
            seen_cmds: list[list[str]] = []

            def _fake_runner(cmd: list[str], **kwargs: object) -> object:
                seen_cmds.append(list(cmd))
                out_path = Path(cmd[cmd.index("--output") + 1])
                write_obj_and_mtl(out_path, _unit_cube_mesh((0.0, 0.0, 0.0), (0.6, 0.5, 0.8)))
                return type("Proc", (), {"returncode": 0})()

            cli_backend = Hunyuan3DCompletionBackend(
                mode="external_cli",
                vram_budget_gb=14.0,
                cli_template=["hunyuan3d", "--output", "{output_obj}", "--vram", "{vram_budget_gb}"],
                subprocess_runner=_fake_runner,
            )
            cli_res = cli_backend.complete(observed_points_world=front_pts, work_dir=Path(tmp) / "hy_work")
            self.assertEqual(cli_res.backend_name, "hunyuan3d_cli")
            self.assertEqual(cli_res.canonical_mesh.num_faces, 12)
            self.assertEqual(len(seen_cmds), 1)

    def test_gravity_locked_aligner_reduces_chamfer_and_free_space_intrusion(self) -> None:
        gt_mesh = _unit_cube_mesh((2.5, 0.2, 0.45), (0.70, 0.50, 0.90), yaw_rad=0.22)
        cam_origin = np.array([0.4, 0.2, 0.88])
        dirs = []
        for dy in np.linspace(-0.8, 0.8, 13):
            for dz in np.linspace(-0.7, 0.3, 10):
                d = np.array([2.1, dy, dz], dtype=np.float64)
                dirs.append(d / np.linalg.norm(d))
        dirs_arr = np.vstack(dirs)
        origins_arr = np.tile(cam_origin, (len(dirs_arr), 1))
        hit_m, hit_t = raycast_triangles_moller_trumbore(
            origins_arr, dirs_arr, gt_mesh.vertices, gt_mesh.faces, min_t=0.1, max_t=5.0
        )
        front_q = origins_arr[hit_m] + hit_t[hit_m, None] * dirs_arr[hit_m]
        rays: list[FreeSpaceRay] = [
            FreeSpaceRay(tuple(cam_origin.tolist()), tuple(p.tolist()), surface_margin_m=0.04)
            for p in front_q
        ]
        for miss_idx in np.where(~hit_m)[0][::3]:
            rays.append(
                FreeSpaceRay(
                    tuple(cam_origin.tolist()),
                    tuple((cam_origin + 4.0 * dirs_arr[miss_idx]).tolist()),
                    surface_margin_m=0.04,
                )
            )

        # Oversized & shifted canonical unit cube before alignment
        canon = _unit_cube_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        unaligned = TriangleMesh(
            vertices=canon.vertices * np.array([1.15, 1.15, 1.10])[None, :] + np.array([2.05, 0.05, 0.48])[None, :],
            faces=canon.faces,
            colors_rgb=canon.colors_rgb,
        )

        aligner = GravityLockedSurfaceAligner(max_iter=200)
        res = aligner.align(
            canonical_mesh=canon,
            measured_points_world=front_q,
            free_space_rays=rays,
            init_center_world=(2.05, 0.05, 0.48),
            init_yaw_rad=0.0,
            init_scale_xyz=(1.15, 1.15, 1.10),
        )
        # Strictly gravity-Z locked (roll=0, pitch=0) and positive scales
        self.assertTrue(np.allclose(res.T_world_canonical[:2, 2], [0.0, 0.0], atol=1e-9))
        self.assertTrue(np.allclose(res.T_world_canonical[2, :2], [0.0, 0.0], atol=1e-9))
        self.assertAlmostEqual(float(res.T_world_canonical[2, 2]), 1.0, places=9)
        self.assertTrue(all(sv > 0.0 for sv in res.scale_xyz))

        ev = OfflineReconEvaluator(voxel_size_m=0.05, chamfer_samples=3000, f_score_tau_m=0.06, seed=1)
        rep_before = ev.evaluate(pred_mesh=unaligned, gt_mesh=gt_mesh, free_space_rays=rays)
        rep_after = ev.evaluate(pred_mesh=res.aligned_mesh, gt_mesh=gt_mesh, free_space_rays=rays)
        self.assertLess(rep_after.chamfer.chamfer_l1_mean_m, rep_before.chamfer.chamfer_l1_mean_m)
        self.assertLess(rep_after.free_space.free_space_intrusion_rate, rep_before.free_space.free_space_intrusion_rate)


class TestPbrColmapAndEvaluator(unittest.TestCase):
    def test_pbr_bundle_zero_absolute_paths_and_colmap_quaternion_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_0", 0, _se3((0.0, 0.0, 0.0), 0.0), published_ns=0)
            ledger.publish_submap_pose("sm_0", 1, _se3((1.0, 0.5, 0.0), math.pi / 4.0), published_ns=200)

            # Create a 64x64 16-bit depth PNG with constant 2.0 m depth at center
            depth_arr = np.full((64, 64), 2.0, dtype=np.float32)
            depth_rel = "frames/d1.png"
            save_depth_16bit_png(root / depth_rel, depth_arr)

            T_obs1 = _se3((0.2, -0.3, 0.0), math.pi / 3.0)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_1",
                    timestamp_ns=100,
                    frame_id="cam:1",
                    submap_id="sm_0",
                    rgb_ref="/tmp/host_only/obs_1.png",
                    depth_16bit_png_ref=depth_rel,
                    T_submap_obs=T_obs1,
                )
            )
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_future",
                    timestamp_ns=500,
                    frame_id="cam:2",
                    submap_id="sm_0",
                    rgb_ref="frames/obs_future.png",
                    T_submap_obs=_se3((4.0, 0.0, 0.0), 0.0),
                )
            )

            # Export COLMAP strictly at (as_of_ns=250, pose_revision=1)
            colmap_dir = root / "colmap_rev1"
            K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_bc = np.array(
                [
                    [0.0, 0.0, 1.0, 0.1],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.88],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            c_info = export_colmap_dataset(
                ledger,
                colmap_dir,
                as_of_ns=250,
                pose_revision=1,
                K=K,
                T_body_cam_optical=T_bc,
                width=64,
                height=64,
                base_dir=root,
                copy_images=False,
                depth_stride=16,
            )
            self.assertEqual(c_info["num_images"], 1)
            self.assertGreater(c_info["num_points3d"], 0)

            img_lines = [
                ln for ln in (colmap_dir / "sparse/0/images.txt").read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ]
            # 2 lines per image; no host absolute path leaked into NAME
            self.assertEqual(len(img_lines), 2)
            parts = img_lines[0].split()
            self.assertEqual(parts[9], "obs_1.png")
            qw, qx, qy, qz = [float(x) for x in parts[1:5]]
            t_cw = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
            R_cw = quaternion_matrix(qw, qx, qy, qz)

            T_wo, _ = ledger.resolve_observation_world_pose("obs_1", pose_revision=1, as_of_ns=250)
            T_wc_expected = T_wo @ T_bc
            T_cw_expected = invert(T_wc_expected)
            self.assertTrue(np.allclose(R_cw, T_cw_expected[:3, :3], atol=1e-6))
            self.assertTrue(np.allclose(t_cw, T_cw_expected[:3, 3], atol=1e-6))
            self.assertTrue(np.allclose(-(R_cw.T @ t_cw), T_wc_expected[:3, 3], atol=1e-6))

            # Verify 2D-3D projection consistency between points3D.txt and images.txt line 2
            pts3d_lines = [
                ln for ln in (colmap_dir / "sparse/0/points3D.txt").read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ]
            p2d_tokens = img_lines[1].split()
            self.assertGreaterEqual(len(p2d_tokens), 3)
            u_obs, v_obs, p3d_id = float(p2d_tokens[0]), float(p2d_tokens[1]), int(p2d_tokens[2])
            p3d_row = pts3d_lines[p3d_id - 1].split()
            X_w = np.array([float(p3d_row[1]), float(p3d_row[2]), float(p3d_row[3])], dtype=np.float64)
            p_cam = R_cw @ X_w + t_cw
            u_reproj = K[0, 0] * (p_cam[0] / p_cam[2]) + K[0, 2]
            v_reproj = K[1, 1] * (p_cam[1] / p_cam[2]) + K[1, 2]
            self.assertAlmostEqual(u_obs, u_reproj, places=2)
            self.assertAlmostEqual(v_obs, v_reproj, places=2)

            # Export PBR bundle from a derived scene & check zero absolute paths
            pts_box, nrm_box = _sample_box_points((2.0, 0.0, 0.45), (0.6, 0.6, 0.9), step=0.06)
            store = HybridSceneStore.build_from_point_observations(
                points_world=pts_box,
                observation_ids=["obs_1"] * len(pts_box),
                submap_ids=["sm_0"] * len(pts_box),
                obs_poses_world={"obs_1": T_wo},
                normals_world=nrm_box,
                pose_revision=1,
                config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=15, mesh_voxel_m=0.05),
            )
            scene = derive_connected_meshes_from_memory(ledger, store, as_of_ns=250, pose_revision=1)
            pbr_dir = root / "pbr"
            manifest_path = export_pbr_asset_bundle(scene, pbr_dir)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertGreater(len(manifest["assets"]), 0)
            for asset in manifest["assets"]:
                for key in ("obj_rel", "mtl_rel", "usda_rel"):
                    self.assertFalse(Path(asset[key]).is_absolute())
                    self.assertTrue((pbr_dir / asset[key]).is_file())
                for slot_path in asset["pbr_slots"].values():
                    self.assertFalse(Path(slot_path).is_absolute())
                    self.assertTrue((pbr_dir / slot_path).is_file())
                usda_txt = (pbr_dir / asset["usda_rel"]).read_text(encoding="utf-8")
                self.assertIn("@./textures/albedo.png@", usda_txt)
                self.assertNotIn(str(root), usda_txt)

    def test_twodgs_runner_serial_budget_and_offline_evaluator_metrics(self) -> None:
        with self.assertRaises(ValueError):
            TwoDGSComparisonRunner(backend="2dgs", vram_budget_gb=18.0)
        with self.assertRaises(ValueError):
            TwoDGSComparisonRunner(backend="pgsr", vram_budget_gb=16.0, serial_only=False)

        cube_a = _unit_cube_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        cube_shifted = _unit_cube_mesh((0.30, 0.0, 0.0), (1.0, 1.0, 1.0))

        iou_same = compute_voxel_iou(cube_a.vertices, cube_a.faces, cube_a.vertices, cube_a.faces, voxel_size_m=0.10)
        self.assertAlmostEqual(iou_same.surface_voxel_iou, 1.0, places=6)
        self.assertAlmostEqual(iou_same.solid_voxel_iou, 1.0, places=6)

        iou_shift = compute_voxel_iou(cube_shifted.vertices, cube_shifted.faces, cube_a.vertices, cube_a.faces, voxel_size_m=0.10)
        self.assertLess(iou_shift.solid_voxel_iou, 0.85)
        self.assertGreater(iou_shift.solid_voxel_iou, 0.40)

        ch_same = compute_chamfer_metrics(cube_a.vertices, cube_a.faces, cube_a.vertices, cube_a.faces, num_samples=8000, tau_m=0.05)
        self.assertLess(ch_same.chamfer_l1_mean_m, 0.025)
        self.assertGreater(ch_same.f_score_at_tau, 0.98)

        ch_shift = compute_chamfer_metrics(cube_shifted.vertices, cube_shifted.faces, cube_a.vertices, cube_a.faces, num_samples=2000, tau_m=0.05)
        self.assertGreater(ch_shift.chamfer_l1_mean_m, 0.10)

        # Free-space rays: ray 1 ends at -0.5 with margin 0.05 (t_free=1.45, cube starts at x=-0.5 -> t=1.50, no intrusion!)
        # ray 2 passes x in [-0.5, 0.5] to hit wall at x=2.0 -> intrudes at t=1.50!
        rays = [
            FreeSpaceRay((-2.0, 0.0, 0.0), (-0.5, 0.0, 0.0), surface_margin_m=0.05),
            FreeSpaceRay((-2.0, 0.0, 0.0), (2.0, 0.0, 0.0), surface_margin_m=0.05),
        ]
        fs = compute_free_space_intrusion(cube_a.vertices, cube_a.faces, rays)
        self.assertEqual(fs.num_valid_rays, 2)
        self.assertEqual(fs.num_intruded_rays, 1)
        self.assertAlmostEqual(fs.free_space_intrusion_rate, 0.5, places=6)
        self.assertAlmostEqual(fs.max_intrusion_depth_m, 2.45, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            out_gs = Path(tmp) / "gs_out"
            out_gs.mkdir(parents=True)
            # Pre-existing stale metrics must be unlinked and NOT silently reused on a no-op run
            (out_gs / "results.json").write_text(json.dumps({"psnr": 99.9, "stale": True}), encoding="utf-8")

            def _noop_gs(cmd: list[str], **kwargs: object) -> object:
                return type("Proc", (), {"returncode": 0})()

            runner_noop = TwoDGSComparisonRunner(backend="pgsr", vram_budget_gb=16.0, subprocess_runner=_noop_gs)
            noop_res = runner_noop.run(colmap_dir=Path(tmp) / "colmap", output_dir=out_gs, dry_run=False)
            self.assertEqual(noop_res["metrics"], {})

            def _fake_gs(cmd: list[str], **kwargs: object) -> object:
                m_dir = Path(cmd[cmd.index("-m") + 1])
                (m_dir / "results.json").write_text(json.dumps({"psnr": 28.4, "ssim": 0.91}), encoding="utf-8")
                return type("Proc", (), {"returncode": 0})()

            runner = TwoDGSComparisonRunner(backend="pgsr", vram_budget_gb=16.0, subprocess_runner=_fake_gs)
            run_res = runner.run(colmap_dir=Path(tmp) / "colmap", output_dir=out_gs, dry_run=False)
            self.assertEqual(run_res["status"], "completed")
            self.assertEqual(run_res["metrics"]["psnr"], 28.4)
            ev = OfflineReconEvaluator(voxel_size_m=0.10, chamfer_samples=1500)
            rep = ev.evaluate(pred_mesh=cube_a, gt_mesh=cube_a, free_space_rays=rays, raw_points_count=1000)
            cmp_res = runner.compare_with_mesh_reconstruction(
                mesh_eval=rep, gs_output_dir=out_gs, gs_mesh=cube_shifted, gt_mesh=cube_a, free_space_rays=rays, evaluator=ev
            )
            self.assertEqual(cmp_res["gs_appearance_metrics"]["ssim"], 0.91)
            self.assertIsNotNone(cmp_res["gs_geometry_eval"])

    def test_end_to_end_smoke_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            smoke_dir = Path(tmp) / "smoke"
            rep = run_offline_recon_smoke(smoke_dir)
            self.assertTrue(rep["chamfer_improved"])
            self.assertTrue(rep["intrusion_improved"])
            self.assertLess(
                rep["eval_after_alignment"]["free_space"]["free_space_intrusion_rate"],
                rep["eval_before_alignment"]["free_space"]["free_space_intrusion_rate"],
            )
            self.assertEqual(rep["o1_reprojection_voxel_rebuilds"], 0)
            self.assertTrue(rep["future_observation_excluded"])
            self.assertEqual(rep["prototype_reused_id"], "proto_chair_001")
            self.assertEqual(rep["hunyuan3d_calls"], 1)
            pbr_manifest = json.loads((smoke_dir / rep["pbr_manifest_rel"]).read_text(encoding="utf-8"))
            reused = [a.get("reused_prototype_id") for a in pbr_manifest["assets"] if a.get("reused_prototype_id")]
            self.assertIn("proto_chair_001", reused)

    def test_astra_audit_regressions_causal_geometry_colmap_and_voxel_iou(self) -> None:
        # 1 & 2 & 3: No fallback semantic_label leak, same-frame distance gate, as_of_ns multi-submap guard,
        # causal time regression rejection, and atomic reproject_poses
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("sm_A", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger.publish_submap_pose("sm_B", 0, _se3((2.0, 0.0, 0.0)), published_ns=0)
        ledger.publish_submap_pose("sm_B", 1, _se3((2.6, 0.0, 0.0)), published_ns=300)
        ledger.record_observation(ImmutableObservation("o1", 100, "cam:1", "sm_A"))
        ledger.record_observation(ImmutableObservation("o2", 120, "cam:2", "sm_B"))
        ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_near",
                instance_id="chair_near",
                observation_id="o1",
                frame_id="cam:1",
                timestamp_ns=100,
                learned_ns=150,
                local_center_xyz=(1.5, 0.0, 0.4),
                local_extent_xyz=(0.5, 0.5, 0.8),
                label="near_chair",
                confidence=0.9,
                feature_model_ver="siglip",
            )
        )
        pts_near, nrm_near = _sample_box_points((1.5, 0.0, 0.4), (0.5, 0.5, 0.8), step=0.06)
        pts_far, nrm_far = _sample_box_points((5.5, 0.0, 0.4), (0.5, 0.5, 0.8), step=0.06)
        store_single = HybridSceneStore.build_from_point_observations(
            points_world=np.vstack([pts_near, pts_far]),
            observation_ids=["o1"] * (len(pts_near) + len(pts_far)),
            submap_ids=["sm_A"] * (len(pts_near) + len(pts_far)),
            obs_poses_world={"o1": _se3((0.0, 0.0, 0.0))},
            normals_world=np.vstack([nrm_near, nrm_far]),
            pose_revision=0,
            config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=10, mesh_voxel_m=0.05),
        )
        # Inject unfiltered future semantic_label on far object: must NOT leak at as_of_ns=200 or even 110
        for obj in store_single.objects:
            obj.semantic_label = "leaked_future_label"

        early_scene = derive_connected_meshes_from_memory(ledger, store_single, as_of_ns=110, pose_revision=0)
        for ent in early_scene.object_entities():
            self.assertIsNone(ent.semantic_label)

        # Distant object sharing o1 must NOT inherit near_chair label
        mid_scene = derive_connected_meshes_from_memory(ledger, store_single, as_of_ns=200, pose_revision=0)
        far_ent = max(mid_scene.object_entities(), key=lambda e: e.center_world_xyz[0])
        near_ent = min(mid_scene.object_entities(), key=lambda e: e.center_world_xyz[0])
        self.assertEqual(near_ent.semantic_label, "near_chair")
        self.assertIsNone(far_ent.semantic_label)

        # Causal regression, reproject_from_ledger horizon preservation & atomic reproject_poses checks
        with self.assertRaises(ValueError):
            mid_scene.reproject_from_ledger(ledger, as_of_ns=150)
        # reproject_from_ledger(ledger) with as_of_ns=None must preserve scene.as_of_ns=200 (never pull t=300 pose!)
        ledger_t = CausalMemoryLedger()
        ledger_t.publish_submap_pose("sm_A", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger_t.publish_submap_pose("sm_A", 1, _se3((5.0, 0.0, 0.0)), published_ns=300)
        ledger_t.record_observation(ImmutableObservation("o1", 100, "cam:1", "sm_A"))
        s_horizon = derive_connected_meshes_from_memory(ledger_t, store_single, as_of_ns=200)
        s_horizon.reproject_from_ledger(ledger_t)
        self.assertEqual(s_horizon.as_of_ns, 200)
        self.assertEqual(s_horizon.object_entities()[0].pose_revision, 0)

        saved_o1_pose = mid_scene.anchor_poses_world["o1"].copy()
        near_ent.pose_revision = 2
        with self.assertRaises(ValueError):
            mid_scene.reproject_poses({"o1": _se3((9.9, 9.9, 0.0))}, pose_revision=1)
        self.assertTrue(np.allclose(mid_scene.anchor_poses_world["o1"], saved_o1_pose))

        # Multi-submap store baked at rev=1: rejected at as_of_ns=200 (sm_B is rev=0), allowed at as_of_ns=300 (sm_A=0, sm_B=1)
        pts_ms, nrm_ms = _sample_box_points((1.3, 0.0, 0.4), (0.6, 0.6, 0.8), step=0.08)
        half = len(pts_ms) // 2
        store_ms = HybridSceneStore.build_from_point_observations(
            points_world=pts_ms,
            observation_ids=["o1"] * half + ["o2"] * (len(pts_ms) - half),
            submap_ids=["sm_A"] * half + ["sm_B"] * (len(pts_ms) - half),
            obs_poses_world={"o1": _se3((0.0, 0.0, 0.0)), "o2": _se3((2.6, 0.0, 0.0))},
            normals_world=nrm_ms,
            pose_revision=1,
            config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=10, mesh_voxel_m=0.06),
        )
        with self.assertRaises(ValueError):
            derive_connected_meshes_from_memory(ledger, store_ms, as_of_ns=200, pose_revision=None)
        allowed_ms = derive_connected_meshes_from_memory(ledger, store_ms, as_of_ns=300, pose_revision=None)
        self.assertEqual(len(allowed_ms.object_entities()), 1)

        # 6 & 7: Large 10m plane without 64-div gap + open floor/ceiling + overlapping & stacked closed cubes solid IoU
        big_v = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
        big_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        gx, gy = np.meshgrid(np.linspace(0.0, 10.0, 11), np.linspace(0.0, 10.0, 11), indexing="ij")
        sub_v = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        sub_f_list = []
        for i in range(10):
            for j in range(10):
                p00, p10, p11, p01 = i * 11 + j, (i + 1) * 11 + j, (i + 1) * 11 + (j + 1), i * 11 + (j + 1)
                sub_f_list.append([p00, p10, p11])
                sub_f_list.append([p00, p11, p01])
        sub_f = np.asarray(sub_f_list, dtype=np.int32)
        iou_big = compute_voxel_iou(big_v, big_f, sub_v, sub_f, voxel_size_m=0.25)
        self.assertAlmostEqual(iou_big.surface_voxel_iou, 1.0, places=5)

        # Open floor (z=0) + ceiling (z=2.0) must NOT fill air at z=1.0
        open_v = np.array(
            [
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                [0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [1.0, 1.0, 2.0], [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        open_f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        iou_open = compute_voxel_iou(open_v, open_f, open_v, open_f, voxel_size_m=0.20)
        self.assertEqual(iou_open.solid_intersection_voxels, iou_open.surface_intersection_voxels)

        # Stacked closed cubes sharing coplanar face at z=1.0 must fill BOTH [0,1] and [1,2]
        s_bot = _unit_cube_mesh((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
        s_top = _unit_cube_mesh((0.5, 0.5, 1.5), (1.0, 1.0, 1.0))
        st_v = np.vstack([s_bot.vertices, s_top.vertices])
        st_f = np.vstack([s_bot.faces, s_top.faces + len(s_bot.vertices)])
        st_ref = _unit_cube_mesh((0.5, 0.5, 1.0), (1.0, 1.0, 2.0))
        iou_stacked = compute_voxel_iou(st_v, st_f, st_ref.vertices, st_ref.faces, voxel_size_m=0.10)
        self.assertGreater(iou_stacked.solid_voxel_iou, 0.95)

        # Overlapping closed cubes must fill union, NOT XOR-hollow overlap
        c1 = _unit_cube_mesh((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
        c2 = _unit_cube_mesh((0.8, 0.5, 0.5), (1.0, 1.0, 1.0))
        ov_v = np.vstack([c1.vertices, c2.vertices])
        ov_f = np.vstack([c1.faces, c2.faces + len(c1.vertices)])
        ov_ref = _unit_cube_mesh((0.65, 0.5, 0.5), (1.3, 1.0, 1.0))
        iou_ov = compute_voxel_iou(ov_v, ov_f, ov_ref.vertices, ov_ref.faces, voxel_size_m=0.10)
        self.assertGreater(iou_ov.solid_voxel_iou, 0.90)

        # 8: Camera optical center height offset (body z=0, eye z=0.88) orients horizontal surface at z=0.40 UP (+Z)
        open_surf_v = np.array([[1.0, -0.5, 0.4], [2.0, -0.5, 0.4], [2.0, 0.5, 0.4], [1.0, 0.5, 0.4]], dtype=np.float64)
        open_surf_f = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        store_eye = HybridSceneStore(
            objects=[
                HybridObjectRecord(
                    object_id="low_table_top",
                    geometric_category="desk_or_table",
                    submap_id="sm_A",
                    anchor_observation_id="o1",
                    mesh_vertices_anchor=open_surf_v,
                    mesh_faces=open_surf_f,
                    mesh_colors_rgb=np.full((4, 3), 160, dtype=np.uint8),
                    center_anchor_xyz=(1.5, 0.0, 0.4),
                    center_world_xyz=(1.5, 0.0, 0.4),
                    obb_extent_lwh_m=(1.0, 1.0, 0.1),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.4,
                    point_count=40,
                    observation_ids=("o1",),
                )
            ],
            anchor_poses_world={"o1": _se3((0.0, 0.0, 0.0))},
        )
        eye_scene = derive_connected_meshes_from_memory(
            ledger, store_eye, as_of_ns=200, pose_revision=0, min_object_component_triangles=2, camera_height_m=0.88
        )
        tbl_ent = eye_scene.get_entity("low_table_top")
        self.assertIsNotNone(tbl_ent)
        assert tbl_ent is not None
        self.assertGreater(float(tbl_ent.normals_anchor[:, 2].mean()), 0.9)

        # 4 & 5 & 9 & 10 (Items 3, 5, 6 in #60): COLMAP causal revisions, hierarchical oid, missing rgb skip,
        # occlusion_mesh causal guard, and occlusion test without same-pixel Z-buffer masking
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                export_colmap_dataset(ledger, root / "bad_colmap", points_world=np.zeros((2, 3)))

            from PIL import Image

            (root / "cam_front").mkdir(parents=True)
            (root / "cam_left").mkdir(parents=True)
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(root / "cam_front/001.png")
            Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8)).save(root / "cam_left/001.png")
            l_col = CausalMemoryLedger()
            l_col.publish_submap_pose("sm_0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
            # Hierarchical oid with '/' + missing image + empty rgb_ref
            l_col.record_observation(ImmutableObservation("cam/front/001", 10, "f:1", "sm_0", rgb_ref="cam_front/001.png"))
            l_col.record_observation(ImmutableObservation("cam/left/001", 20, "f:2", "sm_0", rgb_ref="cam_left/001.png"))
            l_col.record_observation(ImmutableObservation("obs_no_rgb", 25, "f:3", "sm_0", rgb_ref=None))
            l_col.record_observation(ImmutableObservation("obs_missing_file", 30, "f:4", "sm_0", rgb_ref="does_not_exist.png"))

            # Stale point_pose_revisions rejected under as_of_ns constraint; future occlusion_mesh rejected
            with self.assertRaises(ValueError):
                export_colmap_dataset(
                    l_col, root / "bad_rev", as_of_ns=50, points_world=np.array([[1.0, 0.0, 0.88]]),
                    point_observation_ids=["cam/front/001"],
                )
            future_occ_scene = DerivedMeshScene(
                entities=[], as_of_ns=500, pose_revision_cap=0, anchor_poses_world={}
            )
            with self.assertRaises(ValueError):
                export_colmap_dataset(
                    l_col, root / "bad_occ", as_of_ns=50, occlusion_mesh=future_occ_scene
                )

            # Single far point (no same-pixel near point): occluded when wall_occ present, retained when absent
            wall_occ = _unit_cube_mesh((2.0, 0.0, 0.88), (0.2, 4.0, 2.0))
            far_pt = np.array([[3.5, 0.0, 0.88]], dtype=np.float64)
            col_with_wall = export_colmap_dataset(
                l_col,
                root / "col_with_wall",
                as_of_ns=50,
                pose_revision=0,
                convention="robotics_zup",
                width=64,
                height=64,
                base_dir=root,
                copy_images=True,
                points_world=far_pt,
                point_observation_ids=["cam/front/001"],
                point_pose_revisions=[0],
                occlusion_mesh=wall_occ,
            )
            self.assertEqual(col_with_wall["num_images"], 2)
            self.assertEqual(col_with_wall["copied_images_count"], 2)
            self.assertEqual(col_with_wall["skipped_no_rgb"], ["obs_no_rgb"])
            self.assertEqual(col_with_wall["missing_images"], ["obs_missing_file"])
            self.assertTrue((root / "col_with_wall/images/cam_front_001__001.png").is_file())
            self.assertTrue((root / "col_with_wall/images/cam_left_001__001.png").is_file())
            img_wall_lines = [
                ln for ln in (root / "col_with_wall/sparse/0/images.txt").read_text(encoding="utf-8").splitlines()
                if not ln.startswith("#")
            ]
            self.assertEqual(len(img_wall_lines), 4)
            self.assertEqual(img_wall_lines[1].strip(), "")

            export_colmap_dataset(
                l_col,
                root / "col_no_wall",
                as_of_ns=50,
                pose_revision=0,
                convention="robotics_zup",
                width=64,
                height=64,
                base_dir=root,
                copy_images=True,
                points_world=far_pt,
                point_observation_ids=["cam/front/001"],
                point_pose_revisions=[0],
                occlusion_mesh=None,
            )
            img_nowall_lines = [
                ln for ln in (root / "col_no_wall/sparse/0/images.txt").read_text(encoding="utf-8").splitlines()
                if not ln.startswith("#")
            ]
            self.assertIn(" 1", img_nowall_lines[1])

            # 64x64 depth-map occlusion check (matching 64x64 camera)
            save_depth_16bit_png(root / "d64.png", np.full((64, 64), 1.5, dtype=np.float32))
            l_dep = CausalMemoryLedger()
            l_dep.publish_submap_pose("sm_0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
            l_dep.record_observation(
                ImmutableObservation(
                    "d_obs", 10, "f:1", "sm_0", rgb_ref="cam_front/001.png", depth_16bit_png_ref="d64.png"
                )
            )
            export_colmap_dataset(
                l_dep,
                root / "col_depth_occ",
                as_of_ns=50,
                pose_revision=0,
                convention="robotics_zup",
                width=64,
                height=64,
                base_dir=root,
                copy_images=True,
                points_world=far_pt,
                point_observation_ids=["d_obs"],
                point_pose_revisions=[0],
            )
            img_docc = [
                ln for ln in (root / "col_depth_occ/sparse/0/images.txt").read_text(encoding="utf-8").splitlines()
                if not ln.startswith("#")
            ]
            # Depth is 1.5 m (64 backprojected foreground points 1..64) -> far_pt (ID=65 at 3.5 m) must be occluded!
            self.assertEqual(len(img_docc), 2)
            docc_tokens = img_docc[1].split()
            docc_p3d_ids = {int(docc_tokens[k + 2]) for k in range(0, len(docc_tokens), 3)}
            self.assertIn(1, docc_p3d_ids)
            self.assertNotIn(65, docc_p3d_ids)


if __name__ == "__main__":
    unittest.main()
