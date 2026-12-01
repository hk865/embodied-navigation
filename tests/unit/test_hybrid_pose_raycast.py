from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, DoorwayEdge, ImmutableObservation, KeyframeSceneGraph, StairEdge,
    backproject_depth_16bit_to_points, save_depth_16bit_png,
)
from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store import (
    DetailPointResidual, HybridObjectRecord, HybridSceneStore, PlanarMeshPatch, SupportSurfaceMeta,
)
from tests.unit.test_causal_hybrid_memory_store import _DummySim, _DummyVisionClient


def triangle_patch(anchor, vertices, faces):
    return PlanarMeshPatch(anchor, "wall", "s" + anchor, anchor, vertices, faces,
                           (0., 0., 1.), (0., 0., 0.), 1., 3, 0.,
                           source_observation_ids=(anchor,))


class TestLocalRaycast(unittest.TestCase):
    def test_bvh_against_analytic_intersections_before_and_after_pose_update(self):
        rng = np.random.default_rng(738)
        bases = rng.uniform(-1., 1., (100, 3))
        vertices = np.stack([bases, bases + [0.32, 0, 0], bases + [0, 0.32, 0]], axis=1)
        patch_a = triangle_patch("a", vertices.reshape(-1, 3), np.arange(300).reshape(-1, 3))
        store = HybridSceneStore(planar_patches=[patch_a], anchor_poses_world={"a": np.eye(4)})
        rotated = np.array([[0., 0., 1., 2.], [1., 0., 0., -4.],
                            [0., 1., 0., 1.], [0., 0., 0., 1.]])
        for pose in (np.eye(4), rotated):
            if pose is rotated:
                index = store._anchor_indices
                store.reproject_poses({"a": pose}, pose_revision=1)
                self.assertIs(index, store._anchor_indices)
            for sign in (-1, 1):
                for x, y in rng.uniform(-1., 1., (40, 2)):
                    origin = np.array([x, y, 2 * sign])
                    direction = np.array([0, 0, -sign])
                    hit = store.raycast_first_hit(pose[:3, :3] @ origin + pose[:3, 3],
                                                  pose[:3, :3] @ direction)
                    dx, dy = x - bases[:, 0], y - bases[:, 1]
                    inside = (dx >= 0) & (dy >= 0) & (dx + dy <= .32)
                    if inside.any():
                        expected = min((2 - sign * bases[inside, 2]))
                        self.assertAlmostEqual(hit["distance_m"], expected)
                        self.assertEqual(hit["entity_id"], "a")
                    else:
                        self.assertIsNone(hit)

    def test_shared_edge_tiny_faces_and_invalid_rays(self):
        verts = 1e-6 * np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        patch_a = triangle_patch("a", verts, np.array([[0, 1, 2], [0, 2, 3]]))
        store = HybridSceneStore(planar_patches=[patch_a], anchor_poses_world={"a": np.eye(4)})
        for sign in (-1, 1):
            hit = store.raycast_first_hit([5e-7, 5e-7, sign], [0, 0, -sign],
                                          min_range_m=1., max_range_m=1.)
            self.assertEqual(hit["distance_m"], 1.)
        for origin, direction, near, far in [
            ([np.nan, 0, 1], [0, 0, -1], 0, 1), ([0, 0, 1], [np.inf, 0, 0], 0, 1),
            ([0, 0, 1], [0, 0, -1], 1, .5), ([0, 0, 1], [0, 0, 0], 0, 1),
        ]:
            with self.assertRaises(ValueError):
                store.raycast_first_hit(origin, direction, min_range_m=near, max_range_m=far)

    def test_atomic_validation_revision_provenance_and_topology_sync(self):
        store = HybridSceneStore(anchor_poses_world=dict.fromkeys(("a", "b"), np.eye(4)),
                                 anchor_submaps={"a": "sa", "b": "sb"})
        moved = np.eye(4)
        moved[0, 3] = 5
        with self.assertRaises(ValueError):
            store.reproject_poses({"a": moved, "b": np.zeros((4, 4))}, pose_revision=1)
        np.testing.assert_equal(store.anchor_poses_world["a"], np.eye(4))
        with self.assertRaises(ValueError):
            store.reproject_poses({"a": moved}, pose_revision=0)
        store.reproject_poses({"a": moved}, pose_revision=2)
        graph = KeyframeSceneGraph()
        graph.doorways = [DoorwayEdge("R0", "R1", [6, 0, 0], .8, ["a"]),
                          DoorwayEdge("R1", "R2", [7, 0, 0], .5, ["a"])]
        graph.stairs = [StairEdge("S", "F0", "F1", ["a", "b"], [5, 0, 0], [1, 0, 3])]
        self.assertEqual(store.attach_scene_graph_skeleton(graph), 3)
        ids = {edge.edge_id for edge in store.skeleton_edges}
        graph.doorways.reverse()
        graph.doorways[-1].clearance_m = .9
        self.assertEqual(store.attach_scene_graph_skeleton(graph), 0)
        self.assertEqual(ids, {edge.edge_id for edge in store.skeleton_edges})
        door = next(e for e in store.skeleton_edges if e.parent_id == "R0")
        self.assertEqual((door.submap_id, door.joint_origin_anchor, door.clearance_m),
                         ("sa", (1., 0., 0.), .9))
        with tempfile.TemporaryDirectory() as td:
            store.save(td)
            restored = HybridSceneStore.load(td)
            self.assertEqual(restored.resolved_revisions, {"a": 2, "b": 0})
            self.assertEqual(restored.skeleton_edges, store.skeleton_edges)
        graph.stairs.clear()
        store.attach_scene_graph_skeleton(graph)
        self.assertEqual(len(store.skeleton_edges), 2)

    def test_support_rechecked_and_geometry_versions_roundtrip(self):
        square = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        floor = triangle_patch("a", square, faces)
        floor.source_observation_ids = ("a", "c")
        outline = tuple(map(tuple, square))
        surface = SupportSurfaceMeta("surface", "a", "floor", "left", "a", (.5, .5, 0),
                                     (0, 0, 1), (1, 1), (.5, .5, 0), contact_polygon_anchor=outline)
        box = HybridObjectRecord("box", "box", "right", "b", square, faces, np.zeros((4, 3), np.uint8),
                                 (.5, .5, .1), (.5, .5, .1), (1., 1., .2), 0., 0., 4,
                                 observation_ids=("b",), bottom_polygon_anchor=outline)
        detail = DetailPointResidual("detail", "box", "right", "b", square[:1], .1, ("b",))
        store = HybridSceneStore(planar_patches=[floor], support_surfaces=[surface], objects=[box],
                                 detail_residuals=[detail], anchor_poses_world=dict.fromkeys("abc", np.eye(4)))
        store.reproject_poses({"a": np.eye(4)}, pose_revision=1)
        self.assertEqual(surface.supported_object_ids, ("box",))
        offset = np.eye(4)
        offset[1, 3] = 4
        store.reproject_poses({"b": offset}, pose_revision=3)
        self.assertFalse(surface.supported_object_ids)
        self.assertFalse([edge for edge in store.skeleton_edges if edge.relation == "supports"])
        with tempfile.TemporaryDirectory() as td:
            store.save(td)
            restored = HybridSceneStore.load(td)
            self.assertEqual(restored.planar_patches[0].source_observation_ids, ("a", "c"))
            self.assertEqual(restored.planar_patches[0].pose_revision, 1)
            self.assertEqual(restored.detail_residuals["detail"].pose_revision, 3)
            restored.reproject_poses({"b": np.eye(4)}, pose_revision=4)
            self.assertEqual(restored.support_surfaces[0].supported_object_ids, ("box",))

    def test_optical_calibration_matches_intrinsic_projection(self):
        depth = np.ones((2, 2))
        K = np.array([[2., .3, .5], [0., 3., .5], [0., 0., 1.]])
        points = backproject_depth_16bit_to_points(depth, K=K, T_body_cam_optical=np.eye(4), stride=1)
        np.testing.assert_allclose(points @ K.T, [[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
                                   atol=1e-14)
        with self.assertRaises(ValueError):
            backproject_depth_16bit_to_points(depth, K=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            backproject_depth_16bit_to_points(depth, T_body_cam_optical=np.eye(4), convention="robotics_zup")

    def test_depth_reference_and_calibration_fallback(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 2, np.eye(4), published_ns=2)
        ledger.record_observation(ImmutableObservation(
            "a", 1, "f", "s", depth_16bit_png_ref="depth.png",
            metadata={"camera_convention": "pinhole_optical", "K": np.eye(3).tolist(),
                      "T_body_cam_optical": np.eye(4).tolist()}))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(FileNotFoundError, "depth.png"):
                HybridSceneStore.build_from_causal_ledger(ledger, base_dir=td)
            save_depth_16bit_png(Path(td) / "depth.png", np.ones((2, 2)))
            unlocated = HybridSceneStore.build_from_causal_ledger(ledger, base_dir=td, as_of_ns=1)
            self.assertFalse(unlocated.anchor_poses_world)
            store = HybridSceneStore.build_from_causal_ledger(
                ledger, base_dir=td, K={}, T_body_cam_optical={}, stride=1)
            self.assertEqual(store.raw_points_count, 4)
            self.assertEqual(store.resolved_revisions, {"a": 2})


class TestFrameBinding(unittest.TestCase):
    def test_same_pose_new_frame_and_disambiguation_lifetime(self):
        sim = _DummySim()
        client = _DummyVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=Path(td), vision_client=client)
            first = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True)
            daemon.begin_action()
            sim.rgb[:] = 17
            second = daemon.ingest_sensor_frame(run_baseline_vision=True, active_target="chair")
            self.assertNotEqual(first["observation_id"], second["observation_id"])
            record = daemon.causal_ledger._observations[second["observation_id"]]
            self.assertEqual(record.action_epoch, 1)
            from PIL import Image
            with Image.open(record.rgb_ref) as image:
                np.testing.assert_equal(np.asarray(image), sim.rgb)
            daemon.run_contrastive_vision(["chair"], active_target="chair")
            self.assertTrue(daemon.latest_disambiguated_ok)
            daemon.set_active_target("desk")
            self.assertFalse(daemon.latest_disambiguated_ok)
            daemon.run_contrastive_vision(["desk"], active_target="desk")
            with patch.object(client, "segment_text", return_value=[]):
                daemon.run_contrastive_vision(["desk"], active_target="desk")
            self.assertFalse(daemon.latest_disambiguated_ok)
            self.assertIsNone(daemon.latest_disambiguated_kf)
