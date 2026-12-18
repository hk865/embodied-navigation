"""固定轨迹视觉拖影核验的几何、时序与可辨识性测试。"""

from dataclasses import replace
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.localization_mapping.ghost_texture.archive import EchoArchive, aligned_index
from embodied_navigation.localization_mapping.ghost_texture.background import (
    assistance, image_derivative, marginal_information, perturbation_jacobian,
)
from embodied_navigation.localization_mapping.ghost_texture.factors import DRAWS, compatible, matched_draws
from embodied_navigation.localization_mapping.ghost_texture.pairs import (
    appearance, decisions, distinct_views, pair_views,
)
from embodied_navigation.localization_mapping.ghost_texture.replay import load_evidence, view_summary
from embodied_navigation.localization_mapping.ghost_texture.scoring import categories, held_depth
from embodied_navigation.localization_mapping.ghost_texture.support import (
    Visibility, directions, inside, intersect, observe_planes, plane_grid,
)
from embodied_navigation.localization_mapping.ghost_texture.synthetic import evaluate, synthetic_view
from embodied_navigation.localization_mapping.ghost_texture.virtual import increments


PLANE = np.array([[0., 0., 3., 0., 0., 1., 0., 0., 3., .25, .12, 40.]])


class VisibilityTests(unittest.TestCase):
    def test_oblique_plane(self):
        plane = PLANE.copy()
        plane[:, 3:6] = directions(np.array([1., 2., 3.]))
        grid = plane_grid(plane)
        np.testing.assert_allclose((grid[0] - plane[0, :3]) @ plane[0, 3:6], 0., atol=1e-14)
        result = evaluate("oblique")
        self.assertTrue(all(result["matched"]))
        self.assertGreater(min(result["zncc"]), max(result["translate"]))

    def test_leaf_and_circle_and_negative_ray(self):
        planes = np.repeat(PLANE, 4, axis=0)
        planes[2, 10] = .001
        q = np.array([[0., 0., 5.], [1., 0., 5.], [.1, 0., 5.], [0., 0., -1.]])
        hit, _, valid = intersect(np.zeros(3), q, planes)
        np.testing.assert_array_equal(valid, [True, False, False, False])
        self.assertTrue(inside(hit[0], planes[0]))
        self.assertFalse(inside(hit[1], planes[1]))

    def test_occlusion_and_return(self):
        result = evaluate("occlusion")
        self.assertEqual(result["state"], ["HIT", "OCCLUDED", "HIT"])
        self.assertEqual(result["comparison"], [2])
        self.assertTrue(result["reappeared"])
        self.assertFalse(result["enhanced"])

    def test_no_visibility_no_change(self):
        for name in ("absent", "behind", "narrow", "occluded", "mixed", "flat", "same", "late"):
            with self.subTest(name=name):
                result = evaluate(name)
                self.assertFalse(result["pair"])
                self.assertFalse(result["strengthen"])
                self.assertFalse(result["defer"])

    def test_support_rejects_camera_laser_parallax(self):
        obs = synthetic_view("oblique", 0, PLANE[0])
        # 在激光与相机之间的视差区引入相机近景，不能继续以激光命中作为可见证明。
        obs = replace(obs, points=np.vstack([obs.points, [.01, 0., 1.]]))
        view = observe_planes(obs, PLANE, np.array([1]), np.array([True]))
        self.assertEqual(view.state[0], Visibility.OCCLUDED)
        self.assertFalse(view.reference[0])

    def test_missing_old_version_not_a_reference(self):
        obs = synthetic_view("false_free", 0, PLANE[0])
        for seen in (False, True):
            view = observe_planes(obs, PLANE, np.array([0]), np.array([seen]), past=True)
            self.assertEqual(view.reference[0], seen)

    def test_opposite_plane_side(self):
        a = synthetic_view("oblique", 0, PLANE[0])
        b = replace(a, stamp=1., origin=np.array([0., 0., 6.]), laser=np.array([0., 0., 6.]),
                    world_to_camera=np.diag([-1., 1., -1.]))
        views = [(i, observe_planes(obs, PLANE, np.array([1]), np.array([True])))
                 for i, obs in enumerate((a, b))]
        pairs, stats = pair_views(PLANE, views, 1.)
        self.assertTrue(stats["earlier"][0])
        self.assertFalse(stats["same_side"][0])
        self.assertEqual(pairs, {})


class EvidenceTests(unittest.TestCase):
    def test_time_alignment_cannot_borrow_future_image(self):
        t = np.array([1., 2., 3.001])
        np.testing.assert_array_equal(aligned_index(t, np.array([1., 1.99, 3.]), 3.), [0, -1, -1])
        self.assertEqual(int(aligned_index(t, 3., 4.)), 2)

    def test_missing_views_preserve_denominator(self):
        stats = view_summary(4, [], np.full(24, np.nan))
        self.assertEqual(stats["state"].shape, (4, 24))
        self.assertFalse(stats["reference"].any())

    def test_gate_retains_unknown(self):
        t = np.arange(24)[None, :] * .25
        out = decisions(np.array([True]), np.array([4]), t, np.zeros_like(t), {})
        self.assertTrue(out["h"][0])
        self.assertFalse(out["defer"][0])

    def test_reappearance_before_free_cannot_protect(self):
        times = (np.arange(24)[None] - 15.) * .25
        votes = np.zeros_like(times, dtype=np.uint8)
        votes[0, [15, 19, 23]] = [1, 1, 2]
        views = []
        for i in (0, 1):
            obs = synthetic_view("false_free", i, PLANE[0])
            view = observe_planes(obs, PLANE, votes[:, 15+4*i], np.array([True]))
            views.append((i, view))
        pairs, _ = pair_views(PLANE, views, 2.)
        result = decisions(np.array([True]), np.array([1]), times, votes, pairs)
        self.assertTrue(result["reappeared"][0])
        self.assertFalse(result["defer"][0])
        self.assertTrue(result["h"][0])

    def test_pair_alignment_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("decisions", "history"):
                (root/d).mkdir()
            np.savez(root/"decisions/one.npz", frame=[0], row=[2], stamp=[9.])
            times = np.linspace(3.25, 9., 24)[None, :]
            for row, dt in ((1, 0.), (2, .1)):
                np.savez(root/"history/one.npz", frame=[0], row=[row], times=times+dt,
                         votes=np.ones_like(times))
                with self.assertRaises(ValueError):
                    load_evidence(root, "one")

    def test_update_flags_do_not_filter_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "echo.bin"
            path.write_bytes(struct.pack("<dIfffIfffI", 5., 2, 1., 2., 3., 0, 4., 5., 6., 8))
            data = EchoArchive(path)
            np.testing.assert_array_equal(data[0], [[1., 2., 3.], [4., 5., 6.]])

    def test_independent_votes_require_separated_views(self):
        pairs = dict(index=np.zeros(2, int), cur_stamp=np.array([0., 1.]),
                     direction=directions(np.array([[0., 0., 1.], [.01, 0., 1.]])))
        mask = np.ones(2, bool)
        self.assertFalse(distinct_views(1, pairs, mask)[0])
        pairs["direction"][1] = [1., 0., 0.]
        self.assertTrue(distinct_views(1, pairs, mask)[0])
        pairs["cur_stamp"][1] = .2
        self.assertFalse(distinct_views(1, pairs, mask)[0])

    def test_disappearance_and_false_free(self):
        self.assertTrue(evaluate("removed")["strengthen"])
        self.assertTrue(evaluate("false_free")["defer_twice"])
        self.assertFalse(evaluate("false_free")["h"])

    def test_aliased_texture_can_protect_disappeared_surface(self):
        data = evaluate("periodic")
        self.assertEqual(data["state"][1:], ["THROUGH", "THROUGH"])
        self.assertTrue(data["defer_twice"])

    def test_photometric_mismatch_does_not_override_depth(self):
        for case in ("shift", "slow", "wall", "near_wall"):
            result = evaluate(case)
            self.assertFalse(result["enhanced"])
        self.assertEqual(evaluate("near_wall")["matched"], [False, True])

    def test_exposure_gate(self):
        self.assertTrue(evaluate("exposure")["matched"][0])
        self.assertFalse(evaluate("light")["qualified"][0])
        intensity = np.arange(81.).reshape(1, -1)
        partial = np.arange(81)[None, :] < 59
        self.assertFalse(appearance(intensity, intensity, partial)["usable"][0])

    def test_future_categories_partition(self):
        votes = np.array([[1, 1, 1], [0, 0, 0], [2, 2, 2], [1, 2, 0], [0, 2, 3], [3, 3, 0]])
        result = categories(votes)
        np.testing.assert_array_equal(np.sum(list(result.values()), axis=0), np.ones(6))
        self.assertEqual([int(v.sum()) for v in result.values()], [1]*6)

    def test_held_depth_requires_five_valid(self):
        images = np.ones((2, 5, 5), np.uint16) * 2000
        images[:, 1:3, 1:3] = 0
        images[1, 3, 3] = 0
        z = held_depth(images, [[2, 2], [2, 2]], np.array([0, 1]))
        self.assertEqual(z[0], 2.)
        self.assertTrue(np.isnan(z[1]))


class BackgroundTests(unittest.TestCase):
    def test_image_jacobian_matches_numerical_derivative(self):
        camera = PinholeCamera(520., 505., 319., 239.)
        origin = np.array([.02, .03, -.01])
        point = np.array([.2, .3, 3.])
        rotation = Rotation.from_euler("xyz", [.12, -.23, .15]).as_matrix()
        gradient = np.array([.3, -.8])
        dx = image_derivative(camera, rotation @ (point - origin), rotation, gradient)
        jac = perturbation_jacobian(point, dx, origin)

        def evaluate_pose(delta):
            xyz = Rotation.from_rotvec(delta[:3]/4.).apply(point-origin) + delta[3:]
            return camera.project(rotation @ xyz) @ gradient

        epsilon = 1e-6
        numerical = [(evaluate_pose(u) - evaluate_pose(-u)) / (2*epsilon) for u in np.eye(6)*epsilon]
        np.testing.assert_allclose(jac, numerical, atol=1e-7)

    def test_marginalize_brightness_and_constant_edge(self):
        intensity = np.arange(81., dtype=float)[None, :]
        jac = np.stack([intensity, 2*intensity+7., np.ones_like(intensity)], axis=2)
        info = marginal_information(jac, intensity, np.ones_like(intensity, bool))
        np.testing.assert_allclose(info, 0., atol=1e-12)

    def test_complement_can_help_or_hurt_with_fixed_trace(self):
        laser = np.eye(6)
        laser[0, 0] = .1
        self.assertGreater(assistance(laser, np.diag([1, 0, 0, 0, 0, 0]))[2], 0.)
        self.assertLess(assistance(laser, np.diag([0, 1, 0, 0, 0, 0]))[2], 0.)


class ControlTests(unittest.TestCase):
    def test_equal_counts_without_replacement_and_fixed_seed(self):
        available = np.array([True, True, False, True, False, True])
        target = np.array([False, True, False, False, False, True])
        first = matched_draws(np.random.default_rng(9187), available, target)
        again = matched_draws(np.random.default_rng(9187), available, target)
        self.assertEqual(len(first), len(DRAWS))
        np.testing.assert_array_equal(first, again)
        for group in first:
            self.assertTrue(np.all(available[group]))
            self.assertEqual(len(np.unique(group)), int(target.sum()))
        with self.assertRaises(ValueError):
            matched_draws(np.random.default_rng(9187), target, available)

    def test_geometry_requires_time_angle_and_plane_side(self):
        angles = np.deg2rad([10., 14., 10., 16., 68., -10.])
        rays = np.stack([np.cos(angles), np.zeros(6), np.sin(angles)], axis=1)
        usable = compatible(rays[None], np.array([[0., 0., 1.]]), np.arange(6)*.25)
        np.testing.assert_array_equal(usable[0, 0], [False, False, False, True, False, False])
        self.assertFalse(usable[0, 3, 0])

    def test_heldout_coverage_and_shared_errors_are_separate(self):
        raw = dict(g=np.array([1., np.nan, 1., 2., np.nan, 1.]), truth=np.ones(6),
                   frame=np.array([1, 1, 2, 2, 3, 4]))
        for key in ("h", "enhanced", "long_enhanced", "physical", "texture_ref", "shifted", "strict_version"):
            raw[key] = np.array([np.nan, 1., 1.2, 1., np.nan, 1.4])
        stats = increments(raw, raw["frame"] <= 3)
        self.assertEqual(stats["h"], dict(changed=4, frames=2, lost=1, gained=1,
                                          helped=2, harmed=2, improved=1, worsened=1))
