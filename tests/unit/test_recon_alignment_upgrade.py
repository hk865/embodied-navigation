"""Geometry regressions for gravity-locked offline prototype alignment."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets import completion_align as align
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.smoke import _make_box_mesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_eval import FreeSpaceRay, TriangleQuery


class TestAlignmentUpgrade(unittest.TestCase):
    def setUp(self):
        self.box = _make_box_mesh((0, 0, 0), (1, 1, 1))

    def test_projected_seven_parameter_jacobian(self):
        rng = np.random.default_rng(12)
        local, normals = rng.normal(size=(2, 12, 3))
        x = np.array([1., 2., 3., .42, .3, -.7, .21])

        def projected(pose):
            world = (local * np.exp(pose[4:])) @ align._rot_z(pose[3]).T + pose[:3]
            return np.sum(normals * world, axis=1)

        analytic = align._projected_jacobian(local, normals, align._rot_z(x[3]), np.exp(x[4:]))
        numeric = np.column_stack([(projected(x + h) - projected(x - h)) / 2e-6 for h in np.eye(7) * 1e-6])
        np.testing.assert_allclose(analytic, numeric, atol=1e-8)

    def test_nonunit_canonical_ray_metric_inside_and_all_ray_loss(self):
        rays = [
            FreeSpaceRay((-3., 0., 0.), (1.5, 0., 0.), 0., 0.),
            FreeSpaceRay((-3., 2., 0.), (1.5, 2., 0.), 0., 0.),
            FreeSpaceRay((0., 0., 0.), (.2, 0., 0.), 0., 0.),
        ]
        query = TriangleQuery(self.box.vertices, self.box.faces)
        depths, _, ids, _ = align._AlignmentRays(rays).intrusions(query, np.zeros(3), np.eye(3), (2., .5, 1.))
        np.testing.assert_allclose(depths, [2.5, 0., .2])
        np.testing.assert_array_equal(ids, [0])
        solver = align.GravityLockedSurfaceAligner(surface_weight=0., visible_reverse_weight=0., scale_reg_weight=0.,
                                                  free_space_weight=1., free_space_depth_weight=1.,
                                                  depth_sigma_m=1., max_iter=0)
        result = solver.align(canonical_mesh=self.box, measured_points_world=self.box.vertices, free_space_rays=rays,
                              init_center_world=(0, 0, 0), init_yaw_rad=0., init_scale_xyz=(2., .5, 1.))
        self.assertAlmostEqual(result.initial_loss, (2.5 - .5 + .2**2 / 2) / 3)

    def test_active_free_space_depth_jacobian_includes_yaw_and_log_scale(self):
        rays = align._AlignmentRays([FreeSpaceRay((-4., .3, .2), (2., -.1, .1), 0., 0.)])
        query = TriangleQuery(self.box.vertices, self.box.faces)
        params = np.array([.1, .2, 0., .35, .5, -.25, .15])

        def intersection(x):
            return rays.intrusions(query, x[:3], align._rot_z(x[3]), np.exp(x[4:]))

        _, hits, ids, face_ids = intersection(params)
        triangles = self.box.vertices[self.box.faces[face_ids]]
        n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        rotation, scale = align._rot_z(params[3]), np.exp(params[4:])
        n = (n / scale) @ rotation.T
        jacobian = -align._projected_jacobian(hits, n, rotation, scale) / np.sum(n * rays.directions[ids], axis=1)
        numeric = [(intersection(params + h)[0][0] - intersection(params - h)[0][0]) / 2e-6
                   for h in 1e-6 * np.eye(7)]
        np.testing.assert_allclose(jacobian[0], numeric, atol=1e-8)

    def test_canonical_sample_query_matches_world_metric_for_extreme_anisotropy(self):
        rng = np.random.default_rng(6)
        canonical, measured = rng.normal(size=(128, 3)), rng.normal(size=(57, 3))
        scale = np.array([.25, 2.7, .41])
        distance, nearest = align._nearest_scaled_samples(align.cKDTree(canonical), canonical, measured, scale)
        brute = np.linalg.norm((canonical[None, :, :] - measured[:, None, :]) * scale, axis=2)
        np.testing.assert_allclose(distance, brute.min(axis=1), atol=1e-12)
        np.testing.assert_array_equal(nearest, brute.argmin(axis=1))

    def test_rotated_anisotropic_scale_seed_and_single_bvh_build(self):
        scale = np.array([1.7, .51, .8])
        angle = .68
        measured = (self.box.vertices * scale) @ align._rot_z(angle).T + [1., 3., .6]
        solver = align.GravityLockedSurfaceAligner(max_iter=0, scale_reg_weight=0)
        with patch.object(align, "TriangleQuery", wraps=TriangleQuery) as build, \
                patch.object(align, "cKDTree", wraps=align.cKDTree) as sample_trees:
            result = solver.align(canonical_mesh=self.box, measured_points_world=measured, init_yaw_rad=angle)
        build.assert_called_once()
        self.assertEqual(sample_trees.call_count, 2)  # canonical samples and fixed observations
        # A cube permits four equivalent quarter-turn representations.
        delta = result.yaw_rad - angle
        expected = scale if abs(np.cos(delta)) > .5 else scale[[1, 0, 2]]
        np.testing.assert_allclose(result.scale_xyz, expected, atol=1e-8)
        np.testing.assert_allclose(result.translation_xyz, [1., 3., .6])
        self.assertEqual(result.nfev, 4)

    def test_per_camera_projection_and_measured_depth(self):
        pose = np.eye(4)
        view = align.AlignmentCameraView(np.ones((3, 3)), (1., 1., 1., 1.), pose)
        points = np.array([[0., 0., .9], [0., 0., 2.], [4., 0., .9], [0., 0., -1.]])
        normals = np.tile([0., 0., -1.], (4, 1))
        np.testing.assert_equal(view.visible(points, normals, .01), [True, False, False, False])
        rays = align._AlignmentRays([FreeSpaceRay((-2., 0., 0.), (-.5, 0., 0.)),
                                     FreeSpaceRay((2., 0., 0.), (.5, 0., 0.))])
        points = np.array([[-.5, 0., 0.], [.5, 0., 0.], [0., 1., 0.]])
        self.assertEqual(rays.visible(points, points, .01).tolist(), [True, True, False])

    def test_flat_surface_reports_unobservable_directions_and_scale_limit(self):
        plane = align.TriangleMesh(self.box.vertices[:4], np.array([[0, 1, 2], [0, 2, 3]]), self.box.colors_rgb[:4])
        solver = align.GravityLockedSurfaceAligner(max_iter=0, scale_bounds=(.5, 2.), scale_reg_weight=0.)
        result = solver.align(canonical_mesh=plane, measured_points_world=plane.vertices, init_scale_xyz=(2, 1, 1))
        self.assertGreaterEqual(len(result.weak_directions), 3)
        self.assertEqual(result.scale_at_bounds, (True, False, False))

    def test_external_generator_preserves_environment_executable_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root)/"base"
            binary.touch()
            interpreter = Path(root)/"venv"/"bin"/"python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(binary)

            def run(command, **kwargs):
                self.assertEqual(command[0], str(interpreter.absolute()))
                Path(command[-1]).write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

            engine = align.Hunyuan3DCompletionBackend(
                mode="external_cli", cli_template=[str(interpreter), "{output_obj}"], subprocess_runner=run)
            engine.complete(observed_points_world=self.box.vertices, work_dir=root)

    def test_y_up_centimeters_negative_indices_and_isolated_invocations(self):
        with tempfile.TemporaryDirectory() as root:
            outputs = []

            def generate(command, **kwargs):
                path = Path(command[-1])
                outputs.append(path)
                if len(outputs) == 1:
                    path.write_text("v 10 20 30\nv 110 20 30\nv 10 220 30\nf -3 -2 -1 # triangle\n")

            backend = align.Hunyuan3DCompletionBackend(mode="external_cli", cli_template=["generate", "{output_obj}"],
                                                      obj_up_axis="Y", obj_handedness="left", obj_unit_m=.01,
                                                      subprocess_runner=generate)
            completed = backend.complete(observed_points_world=self.box.vertices, work_dir=root)
            vertices = completed.canonical_mesh.vertices
            np.testing.assert_allclose(np.ptp(vertices, axis=0), [1., 0., 2.])
            np.testing.assert_allclose(vertices.min(axis=0) + vertices.max(axis=0), 0., atol=1e-12)
            with self.assertRaises(FileNotFoundError):
                backend.complete(observed_points_world=self.box.vertices, work_dir=root)
            self.assertNotEqual(outputs[0].parent, outputs[1].parent)
