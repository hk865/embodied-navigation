"""Surface fitting, provenance, coverage and finite contact geometry."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store import HybridSceneStore
from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.contact import (
    contact_supported, surface_residuals,
)
from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.planes import (
    _extract_structural_plane_patches,
)
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import ObjectMeshConfig


class TestHybridSurfaceGeometry(unittest.TestCase):
    def test_sloped_plane_fitting_and_rejected_points(self):
        x, y = np.meshgrid(np.linspace(-1, 1, 28), np.linspace(-1, 1, 28))
        plane = np.column_stack((x.ravel(), y.ravel(), 0.12 * x.ravel()))
        bad = np.array([[0.1, 0, 0.16], [-0.4, 0, 0.15], [3, 2, 0.8]])
        pts = np.vstack((plane, bad))
        normal = np.array([-0.12, 0, 1.0])
        normal /= np.linalg.norm(normal)
        ids = np.arange(len(pts)) % 2
        patches, residuals = _extract_structural_plane_patches(
            pts, np.tile(normal, (len(pts), 1)), ids, ["a", "b"], ["room", "room"],
            {"a": np.eye(4), "b": np.eye(4)}, np.zeros(len(pts), bool), ObjectMeshConfig(),
            plane_residual_tol_m=0.02, pose_revision=7,
        )
        self.assertTrue(patches)
        for patch in patches:
            self.assertEqual(patch.source_observation_ids, ("a", "b"))
            self.assertEqual(patch.pose_revision, 7)
            np.testing.assert_allclose(patch.normal_anchor, normal, atol=1e-6)
        retained = np.vstack([r.points_anchor for r in residuals])
        for pt in bad:
            self.assertTrue(np.any(np.linalg.norm(retained - pt, axis=1) < 1e-10))
        self.assertEqual(sum(p.source_point_count for p in patches) + len(retained), len(pts))
        self.assertTrue(all(r.pose_revision == 7 for r in residuals))

    def test_forty_five_degree_ramp_uses_measured_normals(self):
        x, y = np.meshgrid(np.linspace(0, 2, 41), np.linspace(0, 2, 41))
        pts = np.column_stack((x.ravel(), y.ravel(), x.ravel()))
        normal = np.array([-1., 0, 1.]) / np.sqrt(2)
        patches, _ = _extract_structural_plane_patches(
            pts, np.tile(normal, (len(pts), 1)), np.zeros(len(pts), dtype=int),
            ["ramp"], ["s"], {"ramp": np.eye(4)}, np.zeros(len(pts), bool),
            ObjectMeshConfig(),
        )
        self.assertTrue(patches)
        for patch in patches:
            self.assertEqual(patch.plane_kind, "floor")
            np.testing.assert_allclose(patch.normal_anchor, normal, atol=1e-10)

    def test_overlapping_independent_submaps_preserve_both_planes(self):
        x, y = np.meshgrid(np.arange(0, 2, 0.08), np.arange(0, 2, 0.08))
        pts = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        store = HybridSceneStore.build_from_point_observations(
            points_world=np.vstack((pts, pts)), normals_world=np.tile([0, 0, 1], (2 * len(pts), 1)),
            observation_ids=["a"] * len(pts) + ["b"] * len(pts),
            submap_ids=["left"] * len(pts) + ["right"] * len(pts),
            obs_poses_world={"a": np.eye(4), "b": np.eye(4)}, pose_revision=3,
        )
        self.assertEqual({p.submap_id for p in store.planar_patches}, {"left", "right"})
        self.assertTrue(all(p.source_observation_ids == (p.anchor_observation_id,)
                            for p in store.planar_patches))
        self.assertEqual(len({p.plane_id for p in store.planar_patches}), len(store.planar_patches))

    def test_unrepresented_detail_inside_downsampled_voxel_is_preserved(self):
        pts = np.array([[0.001, 0.001, 0.001], [0.046, 0.046, 0.046]])
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts, observation_ids=["a", "a"], submap_ids=["s", "s"],
            obs_poses_world={"a": np.eye(4)}, detail_residual_tol_m=0.01,
        )
        retained = np.vstack([r.points_anchor for r in store.detail_residuals.values()])
        np.testing.assert_allclose(retained, pts)

    def test_nearest_face_interior_edges_and_vertices(self):
        vertices = np.array([[0., 0, 0], [4, 0, 0], [0, 4, 0]])
        points = np.array([[1, 1, 0.01], [2.5, 2.5, 0], [-1, -1, 0], [2, 0, 1]])
        indices, distances = surface_residuals(points, vertices, np.array([[0, 1, 2]]), 0.02)
        np.testing.assert_array_equal(indices, [1, 2, 3])
        np.testing.assert_allclose(distances, [np.sqrt(0.5), np.sqrt(2), 1.0])

    def test_obb_center_uses_projected_bounds_under_uneven_density(self):
        x, y, z = np.meshgrid([-1., -0.90, -0.80, -0.70, 1.], [-0.3, 0.3], [0.2, 0.9])
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        module = "embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.store"
        segment = (np.ones(len(points), bool), np.zeros(len(points)), {})
        with patch(module + ".separate_foreground_objects", return_value=segment), patch(
            module + ".cluster_foreground_objects", return_value=[np.arange(len(points))]
        ):
            store = HybridSceneStore.build_from_point_observations(
                points_world=points, observation_ids=["a"] * len(points),
                submap_ids=["s"] * len(points), obs_poses_world={"a": np.eye(4)},
                normals_world=np.tile([0, 0, 1], (len(points), 1)),
            )
        np.testing.assert_allclose(store.objects[0].center_world_xyz, [0., 0., 0.55], atol=1e-9)
        self.assertGreater(abs(points[:, 0].mean()), 0.3)

    def test_support_rejects_hover_and_inadequate_overlap(self):
        face = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        normal = np.array([0., 0, 1])
        self.assertTrue(contact_supported(face, face + [0.1, 0, 0.01], normal))
        self.assertFalse(contact_supported(face, face + [0.6, 0, 0.01], normal))
        self.assertFalse(contact_supported(face, face + [0, 0, 0.20], normal))
