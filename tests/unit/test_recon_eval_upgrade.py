"""Continuous-triangle, shell topology and evidence-denominator regressions."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import offline_recon_eval as ev
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.smoke import _make_box_mesh


class TestContinuousReconMetrics(unittest.TestCase):
    def test_retriangulated_oblique_plane(self):
        vertices = np.array([[-1., -.8, -.4], [1., -.8, .6], [1., 1.2, 1.], [-1., 1.2, 0.]])
        left = [[0, 1, 2], [0, 2, 3]]
        right = [[0, 1, 3], [1, 2, 3]]
        chamfer = ev.compute_chamfer_metrics(vertices, left, vertices, right,
                                             num_samples=101, tau_m=1e-9)
        self.assertEqual(chamfer.status, "ok")
        self.assertEqual(chamfer.f_score_at_tau, 1.)
        self.assertEqual(chamfer.chamfer_l1_mean_m, 0.)
        self.assertEqual(chamfer.num_pred_samples, 101)
        self.assertEqual(ev.compute_voxel_iou(vertices, left, vertices, right,
                                              voxel_size_m=.08).surface_voxel_iou, 1.)

    def test_projection_edge_vertex_and_multiple_bvh_leaves(self):
        # The containing face's centroid is farther away than every distractor.
        v = [[0., 0., 0.], [100., 0., 0.], [0., 100., 0.]]
        f = [[0, 1, 2]]
        for i in range(32):
            n = len(v)
            v.extend([[i, 0., 2.], [i + .1, 0., 2.], [i, .1, 2.]])
            f.append([n, n + 1, n + 2])
        query = ev.TriangleQuery(v, [[0, 0, 0]] + f)
        np.testing.assert_allclose(query.closest_distances([[1., 1., .2], [1., -1., 0.],
                                                            [-1., -1., 0.]]),
                                   [.2, 1., np.sqrt(2)])
        hit, depth, face = query.first_hit_faces([[.01, .01, 4.]], [[0., 0., -2.]], 0., 3.)
        self.assertTrue(hit[0])
        self.assertEqual(face[0], 2)
        self.assertAlmostEqual(depth[0], 1.)

    def test_shell_cavity_and_free_segment_fully_inside(self):
        outer = _make_box_mesh((0., 0., 0.), (3., 3., 3.))
        inner = _make_box_mesh((0., 0., 0.), (1., 1., 1.))
        verts = np.vstack((outer.vertices, inner.vertices))
        faces = np.vstack((outer.faces, inner.faces[:, ::-1] + len(outer.vertices)))
        surface, solid = ev._voxelize_mesh(verts, faces, .1)
        self.assertNotIn((0, 0, 0), solid)
        self.assertIn((10, 0, 0), solid - surface)
        rays = [ev.FreeSpaceRay((0., 0., 0.), (.4, 0., 0.)),
                ev.FreeSpaceRay((.7, 0., 0.), (1.3, 0., 0.))]
        result = ev.compute_free_space_intrusion(verts, faces, rays)
        self.assertEqual(result.num_surface_crossings, 0)
        self.assertEqual(result.num_starts_inside, 1)
        self.assertEqual(result.free_space_intrusion_rate, .5)
        self.assertAlmostEqual(result.mean_intrusion_depth_all_rays_m, .25)

    def test_sparse_disjoint_shells_bound_flood_and_unbalanced_skin_never_fills(self):
        cube = _make_box_mesh((0., 0., 0.), (1., 1., 1.))
        v, f = cube.vertices, cube.faces
        def local_fill(mask):
            self.assertLessEqual(max(mask.shape), 14)
            return original_fill(mask)

        original_fill = ev.binary_fill_holes
        with patch.object(ev, "binary_fill_holes", side_effect=local_fill) as fill:
            far = np.vstack((v, v + [10000., 0., 0.]))
            faces = np.vstack((f, f + len(v)))
            surface, solid = ev._voxelize_mesh(far, faces, .1)
            self.assertGreater(len(solid), len(surface))
            self.assertEqual(fill.call_count, 2)
            broken = f.copy()
            broken[0] = broken[0, ::-1]
            surface, solid = ev._voxelize_mesh(v, broken, .1)
            self.assertEqual(solid, surface)
            self.assertEqual(fill.call_count, 2)
            # Folded, double-sided open panels balance every directed edge.
            panel = f[2:6]
            surface, solid = ev._voxelize_mesh(v, np.vstack((panel, panel[:, ::-1])), .1)
            self.assertEqual(solid, surface)
            self.assertEqual(fill.call_count, 2)

    def test_empty_inputs_use_null_and_effective_denominators(self):
        empty = np.empty((0, 3))
        report = ev.OfflineReconEvaluator().evaluate(pred_mesh=(empty, empty),
                                                      gt_mesh=(empty, empty))
        json.dumps(report.to_dict(), allow_nan=False)
        self.assertEqual(report.chamfer.status, "both_empty")
        self.assertIsNone(report.voxel_iou.solid_voxel_iou)
        self.assertEqual(report.voxel_iou.solid_union_voxels, 0)
        self.assertIsNone(report.free_space.free_space_intrusion_rate)
        self.assertEqual(report.free_space.num_valid_rays, 0)
        mesh = _make_box_mesh((0., 0., 0.), (1., 1., 1.))
        metrics = ev.compute_chamfer_metrics(empty, empty, mesh.vertices, mesh.faces, num_samples=20)
        self.assertEqual(metrics.status, "empty_prediction")
        self.assertEqual((metrics.num_pred_samples, metrics.num_gt_samples), (0, 20))
        self.assertIsNone(metrics.precision_at_tau)
        self.assertEqual(metrics.recall_at_tau, 0.)
