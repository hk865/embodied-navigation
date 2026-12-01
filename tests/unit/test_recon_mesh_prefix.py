"""Causal plane replay and differential submap mesh refresh."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, HybridSceneStore, ImmutableObservation,
    derive_connected_meshes_from_memory, save_depth_16bit_png,
)
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import ObjectMeshConfig
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.smoke import _make_box_mesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_eval import sample_mesh_surface_uniform


def _translate_y(distance):
    pose = np.eye(4)
    pose[1, 3] = distance
    return pose


class MeshPrefixTests(unittest.TestCase):
    def test_zero_residual_plane_replays_frozen_depth_after_disk_roundtrip(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("room", 0, np.eye(4), published_ns=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_depth_16bit_png(root / "depth.png", np.full((60, 60), 2.0))
            for i, lateral in enumerate([0, 1.5]):
                ledger.record_observation(ImmutableObservation(
                    str(i), i + 1, f"frame{i}", "room", T_submap_obs=_translate_y(lateral),
                    depth_16bit_png_ref="depth.png",
                ))
            late = HybridSceneStore.build_from_causal_ledger(ledger, as_of_ns=2, base_dir=root, stride=2)
            plane = late.planar_patches[0]
            self.assertEqual(set(plane.source_observation_ids), {"0", "1"})
            self.assertEqual(plane.residual_rms_m, 0)
            manifest_path = late.save(root / "store")
            expected = derive_connected_meshes_from_memory(ledger, as_of_ns=1, base_dir=root, stride=2)
            self.assertGreater(plane.vertices_anchor[:, 1].max(),
                               expected.plane_entities()[0].world_vertices()[:, 1].max() + 1)
            for legacy in (False, True):
                if legacy:
                    manifest = json.loads(manifest_path.read_text())
                    del manifest["planar_patches"][0]["source_observation_ids"]
                    manifest_path.write_text(json.dumps(manifest))
                disk = HybridSceneStore.load(root / "store")
                with self.subTest(legacy=legacy):
                    actual = derive_connected_meshes_from_memory(
                        ledger, disk, as_of_ns=1, pose_revision=0, base_dir=root, stride=2,
                    )
                    self.assertEqual(actual.raw_points_count, 900)
                    self.assertEqual(actual.raw_points_count, expected.raw_points_count)
                    self.assertEqual(actual.plane_entities()[0].source_observation_ids, ("0",))
                    np.testing.assert_array_equal(actual.plane_entities()[0].world_vertices(),
                                                  expected.plane_entities()[0].world_vertices())

            from scripts.run_offline_recon_assets import main

            ledger_path = ledger.save(root / "ledger.json")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([
                    "--ledger-json", str(ledger_path), "--hybrid-store-dir", str(root / "store"),
                    "--output-dir", str(root / "output"), "--base-dir", str(root), "--as-of-ns", "1",
                ]), 0)
            cli = json.loads((root / "output/derived_meshes/derived_meshes_manifest.json").read_text())
            self.assertEqual(cli["raw_points_count"], 225)  # CLI depth stride is four pixels
            self.assertEqual(cli["entities"][0]["source_observation_ids"], ["0"])

    def test_uncapped_snapshot_keeps_resolved_revision_on_implicit_refresh(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 0, np.eye(4), published_ns=0)
        ledger.record_observation(ImmutableObservation("frame", 1, "camera", "s"))
        scene = derive_connected_meshes_from_memory(ledger)
        ledger.publish_submap_pose("s", 1, _translate_y(3), published_ns=2)
        scene.reproject_from_ledger(ledger)
        self.assertIsNone(scene.pose_revision_cap)
        np.testing.assert_array_equal(scene.anchor_poses_world["frame"], np.eye(4))
        scene.reproject_from_ledger(ledger, as_of_ns=2)
        np.testing.assert_array_equal(scene.anchor_poses_world["frame"], _translate_y(3))

    def test_frozen_cap_and_differential_submap_parts(self):
        ledger = CausalMemoryLedger()
        for sid in ("left", "right", "far"):
            ledger.publish_submap_pose(sid, 0, np.eye(4), published_ns=0)
            ledger.record_observation(ImmutableObservation(sid, 1, sid, sid))
        for sid, offset in [("left", 1), ("right", 1), ("far", 3)]:
            ledger.publish_submap_pose(sid, 1, _translate_y(offset), published_ns=5)
        ledger.publish_submap_pose("right", 2, _translate_y(2), published_ns=6)
        box = _make_box_mesh((1, 0, .4), (.6, .6, .8))
        points = sample_mesh_surface_uniform(box.vertices, box.faces, num_samples=1500, seed=17)
        local = (points - [1, 0, .4]) / [.3, .3, .4]
        axes = np.argmax(abs(local), axis=1)
        normals = np.eye(3)[axes] * np.sign(local[np.arange(len(points)), axes])[:, None]
        half = len(points) // 2
        owners = ["left"] * half + ["right"] * (len(points) - half) + ["far"] * len(points)
        cfg = ObjectMeshConfig(min_cluster_points=10)
        store = HybridSceneStore.build_from_point_observations(
            points_world=np.vstack([points, points + [4, 0, 0]]),
            observation_ids=owners, submap_ids=owners, obs_poses_world={k: np.eye(4) for k in owners},
            normals_world=np.vstack([normals, normals]), config=cfg,
        )
        scene = derive_connected_meshes_from_memory(ledger, store, as_of_ns=12, pose_revision=0, config=cfg)
        scene.reproject_from_ledger(ledger)
        self.assertEqual(scene.pose_revision_cap, 0)
        self.assertEqual(scene.as_of_ns, 12)
        fused, = [e for e in scene.entities if len(e.source_submaps) == 2]
        distant, = [e for e in scene.object_entities() if e.submap_id == "far"]
        self.assertIn(fused.entity_id, scene.submap_entity_ids["right"])
        self.assertNotIn(distant.entity_id, scene.submap_entity_ids["right"])
        original_mesh = fused.mesh_anchor
        scene.reproject_from_ledger(ledger, pose_revision=1)
        self.assertIs(fused.mesh_anchor, original_mesh)
        distant_mesh = distant.mesh_anchor
        with patch("embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets."
                   "mesh_derivation.mesh_object_surface_nets", side_effect=AssertionError):
            count = scene.reproject_from_ledger(ledger, pose_revision=5, submap_ids=["right"])
        self.assertEqual(count, len(scene.submap_entity_ids["right"]))
        self.assertIs(distant.mesh_anchor, distant_mesh)
        self.assertEqual(scene.entity_rebuild_count, 1)
        self.assertEqual(scene.pose_revision_cap, 5)
        self.assertEqual(fused.source_revisions, {"left": 1, "right": 2})
        self.assertEqual(fused.resolved_revision, fused.source_revisions[fused.anchor_observation_id])
        expected = np.vstack([part.vertices + [0, 1 if oid == "left" else 2, 0]
                              for oid, part in fused.mesh_parts])
        np.testing.assert_allclose(fused.world_vertices().min(axis=0), expected.min(axis=0), atol=1e-6)
        np.testing.assert_allclose(fused.world_vertices().max(axis=0), expected.max(axis=0), atol=1e-6)
        scene.reproject_from_ledger(ledger)
        self.assertEqual(scene.pose_revision_cap, 5)
        self.assertEqual(scene.entity_rebuild_count, 1)
        self.assertEqual(scene.voxel_rebuild_count, 1)
