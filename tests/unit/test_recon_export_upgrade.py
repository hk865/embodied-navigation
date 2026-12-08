"""Independent camera, visibility provenance, texture and publication checks."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, DerivedMeshScene, HybridSceneStore, ImmutableObservation, export_colmap_dataset,
    clean_and_orient_mesh, export_pbr_asset_bundle, save_depth_16bit_png,
)
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets._common import (
    atomic_bundle, gpu_serial_lock, safe_entity_name,
)
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.pbr_colmap_export import (
    _unwrap_face_corners,
)


def _lease(device, ready, acquired, release):
    ready.set()
    with tempfile.TemporaryDirectory() as job_tmp:
        tempfile.tempdir = job_tmp
        with gpu_serial_lock(device) as env:
            if device is not None and env["CUDA_VISIBLE_DEVICES"] != device:
                raise ValueError("GPU lease was not propagated")
            acquired.set()
            release.wait(10)


class ReconExportUpgrade(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ledger = CausalMemoryLedger()
        self.ledger.publish_submap_pose("map", 0, np.eye(4), published_ns=0)
        self.transform = np.eye(4)
        self.transform[:3, :3] = Rotation.from_euler("y", 27, degrees=True).as_matrix()
        self.transform[:3, 3] = [0.2, -0.4, 0.7]
        self.intrinsics = [[9, 0, 4], [0, 8, 2], [0, 0, 1]]
        self.ledger.record_observation(ImmutableObservation(
            "frame", 10, "cam", "map", rgb_ref="rgb.png", depth_16bit_png_ref="depth.png",
            metadata={"K": self.intrinsics, "T_body_cam_optical": self.transform.tolist()},
        ))
        Image.new("RGB", (10, 6)).save(self.root / "rgb.png")
        save_depth_16bit_png(self.root / "depth.png", np.full((6, 10), 2.0))

    def test_calibrated_robotics_depth_matches_colmap(self):
        with patch.object(HybridSceneStore, "build_from_point_observations",
                          wraps=HybridSceneStore.build_from_point_observations) as build:
            HybridSceneStore.build_from_causal_ledger(
                self.ledger, base_dir=self.root, convention="robotics_zup", stride=1,
            )
        points = build.call_args.kwargs["points_world"]
        out = self.root / "dataset"
        export_colmap_dataset(ledger=self.ledger, output_dir=out, base_dir=self.root, depth_stride=1)
        camera = (out / "sparse/0/cameras.txt").read_text().splitlines()[-1]
        self.assertEqual(camera.split()[2:4], ["10", "6"])
        sparse = np.loadtxt(out / "sparse/0/points3D.txt", usecols=(1, 2, 3))
        np.testing.assert_allclose(sparse, points, atol=1e-6)
        np.testing.assert_allclose(points[24], (self.transform @ [0, 0, 2, 1])[:3], atol=1e-8)

    def test_bad_size_preserves_previously_published_bundle(self):
        out = self.root / "dataset"
        export_colmap_dataset(self.ledger, out, base_dir=self.root, max_points3d=0)
        manifest = (out / "colmap_manifest.json").read_bytes()
        save_depth_16bit_png(self.root / "depth.png", np.full((3, 5), 2.0))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            export_colmap_dataset(self.ledger, out, base_dir=self.root)
        self.assertEqual((out / "colmap_manifest.json").read_bytes(), manifest)
        self.assertFalse(any(not s.startswith("#") for s in
                             (out / "sparse/0/points3D.txt").read_text().splitlines()))

    def test_stratification_and_unproven_occluder(self):
        mesh = TriangleMesh(np.empty((0, 3)), np.empty((0, 3), int), np.empty((0, 3), np.uint8))
        def export(cap, **options):
            return export_colmap_dataset(self.ledger, self.root / "model", as_of_ns=10,
                                         base_dir=self.root, depth_stride=1, max_points3d=cap,
                                         occlusion_mesh=mesh, **options)
        full = export(60)
        self.assertEqual(full["occluder_causality"], "unproven")
        point_file = self.root / "model/sparse/0/points3D.txt"
        all_xyz = np.loadtxt(point_file, usecols=(1, 2, 3))
        self.assertEqual(export(4)["num_points3d"], 4)
        np.testing.assert_allclose(np.loadtxt(point_file, usecols=(1, 2, 3)), all_xyz[[7, 22, 37, 52]])
        with self.assertRaisesRegex(ValueError, "provenance"):
            export(0, require_causal_occluder=True)

    def test_secondary_occluder_revision_is_checked(self):
        self.ledger.publish_submap_pose("other", 1, np.eye(4), published_ns=0)
        self.ledger.record_observation(ImmutableObservation("other_obs", 2, "cam2", "other"))
        entity = SimpleNamespace(
            entity_id="wall", anchor_observation_id="frame", pose_revision=0, submap_id="map",
            source_observation_ids=("frame", "other_obs"), source_revisions={"frame": 0, "other_obs": 0},
            source_submaps={"frame": "map", "other_obs": "other"},
        )
        occluder = DerivedMeshScene(entities=[entity], as_of_ns=10, pose_revision_cap=1,
                                    anchor_poses_world={"frame": np.eye(4), "other_obs": np.eye(4)})
        with self.assertRaisesRegex(ValueError, "other_obs"):
            export_colmap_dataset(self.ledger, self.root / "invalid", base_dir=self.root,
                                  as_of_ns=10, pose_revision=1, occlusion_mesh=occluder)

    def test_occluder_provenance_and_completion_writeback(self):
        from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.mesh_derivation import (
            DerivedMeshEntity,
        )

        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        mesh, normals, stats = clean_and_orient_mesh(vertices, faces, np.ones((4, 3), np.uint8), min_component_triangles=2)
        entity = DerivedMeshEntity(
            "patch", "plane_floor", "floor", "map", "frame", 0, np.eye(4), mesh,
            normals, stats, (0.5, 0.5, 0), (1, 1, 0),
        )
        scene = DerivedMeshScene(entities=[entity], as_of_ns=10, pose_revision_cap=0,
                                 anchor_poses_world={"frame": np.eye(4)})

        def export(strict):
            return export_colmap_dataset(
                self.ledger, self.root / "vis", as_of_ns=10, pose_revision=0,
                base_dir=self.root, occlusion_mesh=scene, require_causal_occluder=strict,
            )["occluder_causality"]

        self.assertEqual(export(False), "unproven")
        with self.assertRaisesRegex(ValueError, "provenance"):
            export(True)
        entity.source_observation_ids = ("frame",)
        entity.source_submaps = {"frame": "map"}
        entity.source_revisions = {"frame": 0}
        entity.baked_poses = {"frame": np.eye(4)}
        self.assertEqual(export(True), "causal_scene")
        scene.apply_world_mesh_completion("patch", mesh)
        self.assertEqual(export(False), "unproven")
        with self.assertRaisesRegex(ValueError, "provenance"):
            export(True)
        manifest = export_pbr_asset_bundle(scene, self.root / "assets")
        asset = json.loads(manifest.read_text())["assets"][0]
        self.assertEqual(asset["geometry_provenance"], "unproven")
        self.assertEqual(asset["source_observation_ids"], ["frame"])
        self.assertEqual(asset["source_revisions"], {"frame": 0})
        self.assertEqual(asset["resolved_revision"], 0)

    def test_charts_and_safe_atomic_replacement(self):
        mesh = TriangleMesh(np.eye(3), np.array([[0, 1, 2], [2, 1, 0]]), np.eye(3, dtype=np.uint8))
        expanded, normals, uv, _ = _unwrap_face_corners(mesh, mesh.vertices)
        self.assertEqual(expanded.num_vertices, 6)
        self.assertLess(uv[:3, 0].max(), uv[3:, 0].min())
        self.assertEqual(safe_entity_name("../../escape").count("/"), 0)
        self.assertNotEqual(safe_entity_name("a/b"), safe_entity_name("a_b"))
        directory = self.root / "data"
        with atomic_bundle(directory, "receipt") as stage:
            (stage / "receipt").touch()
            (stage / "stale.bin").touch()
        with atomic_bundle(directory, "receipt") as stage:
            (stage / "receipt").write_text("new")
        self.assertEqual((directory / "receipt").read_text(), "new")
        self.assertFalse((directory / "stale.bin").exists())

    def test_device_lease_excludes_another_process(self):
        device = "GPU-12345678-1234-1234-1234-123456789abc"
        ctx = multiprocessing.get_context("spawn")
        ready, acquired, release = [ctx.Event() for _ in range(3)]
        child = ctx.Process(target=_lease, args=(device, ready, acquired, release))
        with gpu_serial_lock(device):
            child.start()
            self.assertTrue(ready.wait(10))
            self.assertFalse(acquired.wait(0.1))
        try:
            self.assertTrue(acquired.wait(10))
        finally:
            release.set()
            child.join(10)
        self.assertEqual(child.exitcode, 0)
