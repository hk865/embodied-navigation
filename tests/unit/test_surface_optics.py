"""连续面拓扑、传感器分工、多视角层间距与材质拒判的数值验收。"""

from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh

_ROOT = Path(__file__).resolve().parents[2]/"experiments"
sys.path[:0] = [str(_ROOT/k) for k in ("continuous-surface-feedback", "isaac-robot-reconstruction",
                                       "isaac-surface-reconstruction")]
try:
    from epipolar_calibration import constraint, recover
    from calibration_stress import calibrated, stable_masks, variants
    from coarse_focus import BASE, DEPTH, pool_depth
    from frozen_layers import label_rays, load_masks, visual_exclusion
    from echo_pairs import pair_slots
    from contact_field import ContactField, query
    from optical_paths import diversity, restrict_paths
    from score_panels import panel_names
    from repeat_parallax import compare_intervals, consensus, disjoint_peers, repeat
    from laser_support import intensity_control
    from layer_parallax import mirror_depth, neighbors, project
    from near_layer import gap_rows, parallax_gap, second_layer
    from observations import Rig
    from optical_boundary import support
    from score_layers import metrics
    from separate_layers import dominance, separate, make_catalog
    from visual_support import concatenate_tracks
    from surface_graph import Charts, bind_surface, continuous_mesh, links, local_planes
finally:
    del sys.path[:3]


def _mesh(vertices, faces):
    return TriangleMesh(np.asarray(vertices, np.float32), np.asarray(faces, np.int32),
                        np.full((len(vertices), 3), 180, np.uint8))


def _corner():
    return _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]],
                 [[0, 1, 2], [1, 3, 2], [1, 4, 3]])


class SheetTest(unittest.TestCase):
    def test_shared_edge_crosses_grid_but_not_fold(self):
        m = _corner()
        g = Charts.build(m)
        self.assertEqual(len(g.area), 3)
        a, b, c = g.sheet[g.tile]
        self.assertEqual(a, b)
        self.assertNotEqual(b, c)
        self.assertAlmostEqual(g.area.sum(), 1.5)
        self.assertEqual(g.neighbors.shape, (1, 2))

    def test_nonmanifold_and_vertex_touch_are_not_adjacency(self):
        f = np.array([[0, 1, 2], [1, 0, 3], [1, 0, 4], [4, 5, 6]])
        i, j = links(f, 7)
        self.assertEqual(len(i)+len(j), 0)

    def test_shared_vertices_locked_at_fold(self):
        m = _corner()
        g = Charts.build(m)
        before = m.vertices.copy()
        fit = dict(axis=g.normal, center=g.point+g.normal*.004, use=np.ones(3, bool),
                   offset_sigma=np.full(3, .003))
        revised = continuous_mesh(m, g, fit)
        np.testing.assert_array_equal(m.vertices, before)
        np.testing.assert_array_equal(revised.faces, m.faces)
        np.testing.assert_array_equal(revised.vertices[[1, 3]], m.vertices[[1, 3]])
        self.assertGreater(revised.vertices[2, 2], 0.)
        self.assertLess(revised.vertices[2, 2], .004)
        held = continuous_mesh(m, g, fit, border=1)
        np.testing.assert_array_equal(held.vertices, before)

    def test_laser_scatter_is_not_parameter_noise(self):
        xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T*.05
        pts = np.c_[xy, np.ones(len(xy))*2]
        xx = pts.T @ pts
        g = SimpleNamespace(normal=np.array([[0., 0., -1.]]))
        planes = local_planes(g, np.array([len(pts)]), np.sum(pts, 0)[None],
                              xx[np.triu_indices(3)][None], np.array([4]))
        self.assertTrue(planes["use"][0])
        self.assertAlmostEqual(planes["offset_sigma"][0], .003)
        self.assertAlmostEqual(planes["scatter"][0, 2, 2], 0.)
        self.assertLess(planes["axis"][0, 2], -.99)
        data = dict(planes, tile_frames=np.c_[np.zeros(4, int), np.arange(4)],
                    radius=[.2], hits=[25])
        surface, patches = bind_surface("branch", 0, data, [13], [2], pts[4:5])
        self.assertTrue(surface.frozen)
        self.assertEqual(patches[0].surface_id, surface.surface_id)
        self.assertEqual(patches[0].submap_id, "branch")
        self.assertEqual(surface.source_frames, (0, 1, 2, 3))
        self.assertEqual(surface.visual_point_ids, (13,))
        self.assertFalse(surface.covariance.flags.writeable)

    def test_angle_response_alone_does_not_identify_material(self):
        cell = np.repeat([0, 1], 8)
        angle = np.tile([.1, .3, .5, .7], 4)
        measured = angle*.1
        result = intensity_control(cell, (angle*10).astype(int), measured, angle, 2)
        self.assertAlmostEqual(result["intensity_cosine_r"], 1.)
        np.testing.assert_allclose(result["intensity_z"], 0., atol=1.e-12)
        np.testing.assert_allclose(result["intensity_slope"], 0., atol=1.e-12)

    def test_votes_from_one_host_cannot_fill_connected_frame(self):
        m = _corner()
        x = np.tile(m.vertices[m.faces[0]].mean(0), (12, 1))
        one = support(m, np.arange(2), x, np.zeros(12))
        multiple = support(m, np.arange(2), x, np.arange(12))
        self.assertEqual(one[0], 1.)
        np.testing.assert_allclose(multiple, one*12)


class RepeatTest(unittest.TestCase):
    def test_uncertain_mask_is_separate_from_stable_contact(self):
        masks = {name: np.array([True, True, False, False]) for name, _ in variants()}
        self.assertEqual(len(masks), 19)
        self.assertIn("yaw_mdeg-25", masks)
        masks["z_mm+5"][1] = False
        masks["yaw_mdeg-1000"][0] = False
        masks["focal_permille+10"][2] = True
        result = stable_masks(masks)
        np.testing.assert_array_equal(result["fine"], [1, 1, 0, 0])
        np.testing.assert_array_equal(result["small"], [1, 0, 0, 0])
        np.testing.assert_array_equal(result["small_uncertain"], [0, 1, 0, 0])
        self.assertFalse(result["wide"].any())
        np.testing.assert_array_equal(result["wide_uncertain"], [1, 1, 1, 0])

    def test_epipolar_cross_score_and_focal_observability(self):
        rng = np.random.default_rng(440)
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[[1, 3], 0, 3] = [.21, -.37]

        def project():
            samples = []
            for i in (0, 2):
                points = rng.uniform([-1., -.7, 2.3], [1., .7, 5.], size=(75, 3))
                def pixels(camera):
                    local = (points-camera[:3, 3]) @ camera[:3, :3]
                    return local[:, :2]*360./local[:, 2:]
                samples.append(np.c_[np.full(len(points), i), np.full(len(points), i+1),
                                     pixels(poses[i]), pixels(poses[i+1])])
            return samples

        self.assertEqual(recover(poses, project(), 362.)["status"], "unobservable")
        poses[[1, 3], :3, :3] = Rotation.from_euler("y", [.13, -.17]).as_matrix()
        trial = project()
        np.testing.assert_allclose(constraint(poses, trial[0])(360.), 0., atol=1.e-11)
        result = recover(poses, trial, 362.)
        self.assertAlmostEqual(result["combined"], 360., places=5)
        self.assertTrue(result["cross_improves"])
        self.assertEqual(recover(poses, [trial[0], trial[1][:0]], 362.)["status"], "unobservable")

    def test_mount_perturbation_uses_optical_frame(self):
        view = np.eye(4)
        view[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        nominal = [32, 24, 100.]
        updated, camera = calibrated({"host": view}, nominal, 15., -250., 5.)
        np.testing.assert_allclose(np.array(updated["host"])[:3, 3], [.015, 0., 0.], atol=1.e-15)
        np.testing.assert_array_equal(view[:3, 3], 0.)
        self.assertAlmostEqual(camera[2], 100.5)
        self.assertEqual(nominal[2], 100.)

    def test_matching_windows_share_no_photo(self):
        poses = np.repeat(np.eye(4)[None], 45, axis=0)
        poses[:, 0, 3] = np.linspace(-1., 1., len(poses))
        groups = [set(), set()]
        for index, host, peers in disjoint_peers(poses):
            self.assertNotIn(host, peers)
            self.assertGreaterEqual(len(peers), 2)
            groups[index].update([host, *peers])
        self.assertGreaterEqual(min(map(len, groups)), 5)
        self.assertFalse(groups[0] & groups[1])

    def test_consensus_limits_large_single_host_and_retains_negative_sign(self):
        frame = np.repeat(np.arange(6), [500, 4, 4, 4, 4, 4])
        spacing = np.where(frame == 0, .31, .018)
        sigma = np.full(len(frame), .003)
        center, _, count, good = consensus(frame, spacing, sigma, 6)
        self.assertTrue(good)
        self.assertEqual(count, 6)
        self.assertAlmostEqual(center, .018)
        self.assertFalse(consensus(frame, -spacing, sigma, 6)[-1])
        self.assertFalse(consensus(frame, spacing, sigma*2, 6)[-1])
        self.assertFalse(consensus(frame*0, spacing, sigma, 6)[-1])

    def test_disagreement_is_not_a_back_plate(self):
        left = np.tile([.018, .001, 12., True], (4, 1))
        right = left.copy()
        right[:, 0] = [.021, .082, .018, np.nan]
        right[2, 3] = 0
        np.testing.assert_array_equal(compare_intervals(left, right, np.full(4, .003)),
                                      [True, False, False, False])

    def test_no_photographs_produce_no_confirmations(self):
        g = dict(sheet=np.array([0, 0]), neighbors=np.array([[0, 1]]), use=np.ones(2, bool))
        tracks = dict(frame=np.zeros(0, int), tile=np.zeros(0, int), corner=np.zeros(0), contrast=np.zeros(0))
        flow = SimpleNamespace(poses=np.repeat(np.eye(4)[None], 13, axis=0))
        result = repeat(g, tracks, flow, np.ones(2, bool))
        self.assertFalse(result["repeated"].any())
        self.assertEqual(result["repeat_hits"].sum(), 0)

    def test_independent_sources_do_not_clear_physical_contacts(self):
        masks = dict(clipped=np.array([True, False]), coherent=np.zeros(2, bool),
                     reinforced=np.array([False, True]))
        rays = dict(label_rays(masks, ("refined", "all_risks"), np.array([1, 0, -1]), np.arange(2)))
        np.testing.assert_array_equal(rays["all_risks"], [True, True, False])
        np.testing.assert_array_equal(rays["refined"], [False, True, False])


class EchoTest(unittest.TestCase):
    def test_shared_vertices_accumulate_per_sheet(self):
        mesh = _corner()
        graph = dict(sheet=np.array([0, 0, 1]), tile=np.arange(3))
        field = ContactField(mesh, graph)
        self.assertEqual(field.corners[0, 1], field.corners[1, 0])
        self.assertNotEqual(field.corners[1, 0], field.corners[2, 0])
        faces = np.repeat([0, 2], 12)
        weights = np.repeat([[0., 1., 0.], [1., 0., 0.]], 12, axis=0)
        field.add(faces, weights, faces >= 0, faces == 0, faces < 0)
        out = field.export(graph, np.array([12., 0., 12.]), np.array([12., 0., 6.]))
        context = dict(paired=np.ones(3, bool), combined=np.ones(3, bool))
        labels = query(out, np.array([1, 2, -1]), np.array([[1., 0., 0.]]*3), graph["tile"], context)
        np.testing.assert_array_equal(labels["resolved"], [True, False, False])
        self.assertFalse(labels["contested"].any())

    def test_unseen_back_layer_and_ambiguous_hole(self):
        graph = dict(sheet=np.array([0, 0, 1]), tile=np.arange(3))
        field = ContactField(_corner(), graph)
        field.add(np.zeros(9, int), np.array([[1., 0., 0.]]*9), np.zeros(9, bool), np.zeros(9, bool),
                  np.ones(9, bool))
        out = field.export(graph, np.zeros(3), np.zeros(3))
        context = dict(paired=np.zeros(3, bool), combined=np.array([False, False, True]))
        labels = query(out, np.array([0, 2, -1]), np.array([[1., 0., 0.]]*3), graph["tile"], context)
        np.testing.assert_array_equal(labels["resolved"], [False, True, False])
        np.testing.assert_array_equal(labels["contested"], [True, False, False])

    def test_firing_keys_select_nearest_without_echo_id(self):
        raw = dict(offset=np.array([2, 1, 2, 1, 3, 3]), channel=np.zeros(6, int), emitter=np.ones(6, int),
                   echo=np.zeros(6), flags=np.array([64, 0, 64, 64, 0, 0]),
                   xyz=np.c_[[5., 0., 3., 4., 1., 4.], np.zeros((6, 2))])
        result = pair_slots(raw)
        np.testing.assert_array_equal(result.nearest, [3, 2])
        np.testing.assert_array_equal(result.farther, [-1, 0])
        self.assertEqual(result.unobserved, 1)
        with self.assertRaisesRegex(ValueError, "双槽"):
            pair_slots({k: v[:-1] for k, v in raw.items()})
        with self.assertRaisesRegex(ValueError, "多于"):
            pair_slots(dict(raw, offset=np.array([2, 2, 2, 2, 3, 3])))
        raw["xyz"][0, 1] = 1.
        with self.assertRaisesRegex(ValueError, "测角"):
            pair_slots(raw)

    def test_neighbor_vote_stops_before_unsupported_sheet(self):
        ids = np.arange(32) % 4
        sheet = np.zeros(4, int)
        self.assertTrue(diversity(sheet, ids, np.arange(32), ids < 3)[0])
        self.assertFalse(diversity(sheet, ids, ids, ids < 3)[0])
        graph = dict(sheet=sheet, neighbors=np.array([[0, 1], [1, 2], [2, 3]]))
        full = np.ones(4, bool)
        table = dict(paired_counts=np.array([95, 0, 88, 0]), paired_hits=np.full(4, 100),
                     paired=full, deep_path=~full, near_path=~full, combined=full, shifted=np.array([], bool))
        empty = np.array([], int)
        tracks = dict(tile=empty, checked=empty>0, far=empty>0, mirror=empty, ratio=empty)
        layer = restrict_paths(graph, table, tracks, dict(ids=empty))
        np.testing.assert_array_equal(layer["bounded"], [True, True, True, False])
        self.assertEqual(panel_names(dict(order=["split", "open"])), ["split_clear", "open", "split_solid"])


class ParallaxTest(unittest.TestCase):
    def test_untextured_history_retains_laser(self):
        g = dict(sheet=np.array([0, 0, 1]), area=np.ones(3), hits=np.full(3, 40), views=np.full(3, 5),
                 behind=np.zeros(3), cosine_std=np.ones(3), intensity_slope=np.ones(3), intensity_z=np.ones(3),
                 use=np.ones(3, bool))
        tracks = concatenate_tracks([])
        masks = separate(g, dict(observed=np.full(3, 8), median=np.full(3, 50.)), tracks)
        self.assertTrue(masks["first"].all() and masks["unknown"].all())
        self.assertFalse(masks["coherent"].any() or masks["candidate"].any())
        self.assertEqual(make_catalog(g, tracks, masks)["x"].shape, (0, 3))

    def test_rotation_cannot_distinguish_depth(self):
        poses = np.tile(np.eye(4), (6, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", np.arange(6)*.05).as_matrix()
        self.assertEqual(neighbors(poses, 0), [])
        uv, _ = project(np.array([[0., .2, 3.]]), poses[4], Rig(640, 480, 350.), np.array([[.2, 1., 1.4]]))
        np.testing.assert_array_equal(uv[0, 0], uv[0, 2])

    def test_one_reflection_predicts_virtual_depth(self):
        class Wall:
            def trace(self, origins, directions):
                np.testing.assert_allclose(directions, [[0., 0., -1.]])
                return origins[:, 2]+1., np.zeros(1, int), None
        ratio = mirror_depth(Wall(), np.zeros(3), np.array([[0., 0., 2.]]), np.array([[0., 0., 1.]]))
        self.assertAlmostEqual(ratio[0], 2/5)

    def test_signed_gap_with_forward_translation_and_zero_parallax(self):
        gap = np.array([.18, -.11, .0, .2, .03])
        z = np.full_like(gap, 3.)
        rows = []
        for dx, dz in ((.25, .11), (-.39, -.05), (.49, .08)):
            x = np.stack([np.full_like(z, dx), np.zeros_like(z), z+dz], 1)
            x[3, 0] = 0.
            v = np.tile([0., 0., 1.], (len(z), 1))
            q = x+v*gap[:, None]
            residual = 360.*(q[:, :2]/q[:, 2:]-x[:, :2]/x[:, 2:])
            j, dz = gap_rows(x, v, residual, 360.)
            rows.append((j, dz, residual))
        result = parallax_gap(*(np.stack(x) for x in zip(*rows)), np.ones((3, 5), bool))
        np.testing.assert_array_equal(result["measured"], [True, True, True, False, True])
        np.testing.assert_allclose(result["gap"][[0, 1, 2, 4]], gap[[0, 1, 2, 4]], atol=1.e-9)
        np.testing.assert_array_equal(result["separated"], [True, True, False, False, False])

    def test_shallow_separation_requires_multiple_places_and_viewpoints(self):
        g = dict(sheet=np.array([0, 0, 0]), area=np.ones(3))
        ids = np.arange(30)
        tracks = dict(tile=ids % 3, frame=ids//3)
        table = dict(measured=np.ones(30, bool), separated=np.ones(30, bool), gap=np.full(30, .18))
        masks = dict(first=np.ones(3, bool))
        self.assertTrue(second_layer(g, tracks, ids, table, masks)["slab"].all())
        tracks["frame"][:] = 0
        self.assertFalse(second_layer(g, tracks, ids, table, masks)["slab"].any())
        tracks["frame"] = ids
        table["gap"][::2] *= -1.
        self.assertFalse(second_layer(g, tracks, ids, table, masks)["slab"].any())

    def test_low_frequency_rejects_flat_ambiguous_and_single_views(self):
        costs = np.full((4, 4, len(DEPTH)), 30.)
        costs[:, :, 4] = 1.
        costs[:, 1] = 3.
        costs[:, 2, BASE+2] = 1.
        valid = np.ones_like(costs, bool)
        valid[1:, 3, 4] = False
        _, _, _, behind = pool_depth(np.arange(4), costs, valid)
        np.testing.assert_array_equal(behind, [True, False, False, False])

    def test_far_evidence_does_not_erase_front_or_imply_mirror(self):
        tiles = np.arange(60) % 3
        g = dict(sheet=np.array([0, 0, 0]), area=np.ones(3), hits=np.full(3, 40), views=np.full(3, 5),
                 behind=np.zeros(3), cosine_std=np.ones(3), intensity_slope=np.ones(3), intensity_z=np.ones(3))
        light = dict(observed=np.full(3, 8), median=np.full(3, 50.))
        yes = np.ones(len(tiles), bool)
        tracks = dict(tile=tiles, frame=np.arange(len(tiles))//3, far=yes, checked=yes, fixed=~yes, reflected=~yes)
        result = separate(g, light, tracks)
        self.assertTrue(result["first"].all() and result["coherent"].all())
        self.assertFalse(result["candidate"].any())
        tracks["reflected"] = yes
        self.assertTrue(separate(g, light, tracks)["candidate"].all())
        g["behind"][0:2] = 100
        result = separate(g, light, tracks)
        self.assertFalse(result["candidate"].any())
        self.assertTrue(result["risk"].all())
        self.assertFalse(np.any(dominance(np.zeros(4), np.zeros(4)) > 1.e-8))

    def test_miss_does_not_reuse_last_triangle(self):
        masks = dict(coherent=np.ones(1, bool), addition=np.zeros(1, bool), clipped=np.ones(1, bool))
        rays = dict(label_rays(masks, ("clipped", "refined"), np.array([-1, 0]), np.array([0])))
        np.testing.assert_array_equal(rays["refined"], [False, True])
        self.assertTrue(visual_exclusion(masks, np.array([0]), slice(None))[0])
        self.assertIsNone(metrics(0, 0, 7)["precision"])
        self.assertEqual(metrics(0, 0, 7)["fn"], 7)

    def test_rejects_cross_revision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("physical", "layers", "support"):
                np.savez(root/(name+".npz"), identity=np.array([1]))
            atomic_write_json(root/"layers.json", dict(revision="prior-"+sha256_file(root/"physical.npz"),
                support=sha256_file(root/"support.npz"), layers=sha256_file(root/"layers.npz")))
            load_masks(root, False)
            np.savez(root/"physical.npz", identity=np.array([2]))
            with self.assertRaises(ValueError):
                load_masks(root, False)
