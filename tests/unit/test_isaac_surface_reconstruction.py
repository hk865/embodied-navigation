"""覆盖观测隔离、跨扫配对、几何接缝、实例竞争和外观图集，无需启动仿真器。"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json


_EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "isaac-surface-reconstruction"
sys.path.insert(0, str(_EXPERIMENT))
try:
    from assemblies import attach
    from assessment import scores
    from atlas_filter import rearrange
    from combine_surveys import select
    from completion_eval import filter_generated
    from contact_reveal import outline, flat
    from export_scene import display_sheets
    from floor_eval import balls, compare, component
    from support_planes import level_mesh
    from orientation_check import admissible, areas
    from proposal_alignment import separate
    from proposal_views import select as choose_camera
    from proposal_consensus import agrees, check_inputs
    from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
    from instance_eval import one_assignment
    from link_instances import associate, membership, resolve
    from observations import Training, perturb_depth, Rig, read_laser, read_beams
    from map_localization import plane_rows, image_rows, propagate
    from sweep_alignment import align_packet, sweep_path
    from embodied_navigation.common.geometry.lie import se3_exp
    from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
    from occlusion_eval import pulse_ids
    from radiometry import estimate
    from relocalize import consensus, mean_transform
    from room_audit import object_lookup, subtotal
    from surface_adjust import adjacent, smooth
    from surface_instances import classify
    from surface_mesh import compact, texture_lookup
    from vertical_surfaces import strips, tessellate
    from view_plan import plan
    from view_coverage import distributed, marginal_order, selections
    from planar_edges import support_height, seeds, rectangle, sides
    from planar_items import assign_regions, confirm
    from planar_audit import score_region
    from scale_validation import compare_beams, split as split_scans, prepare as split_laser_files
finally:
    sys.path.pop(0)


class PlanarItemTests(unittest.TestCase):
    def test_plane_is_not_shifted_by_height_bins(self):
        vertices = np.array([[0., 0., .76], [1., 0., .76], [1., .7, .76]])
        mesh = TriangleMesh(vertices, np.array([[0, 1, 2]]), np.full((3, 3), 100, np.uint8))
        self.assertAlmostEqual(support_height(mesh), .76)

    def test_boundaries_recovered_across_occlusion(self):
        photos = np.full((5, 251, 251), 4., dtype=np.float32)
        photos[:, 78:183, 66:186] = 37.
        photos[:2, 110:140, 70:124] = np.nan
        photos[0, 111:122] = 220.
        point = np.array([.25, -.5, .73])
        result = rectangle(photos, point)
        np.testing.assert_allclose(result["rect"][:2], point[:2], atol=.018)
        np.testing.assert_allclose(result["rect"][2:4], [.12, .105], atol=.017)
        support = (sides(photos, point, result["rect"]) >= .55).sum(0)
        self.assertTrue(confirm(.15, support))
        self.assertFalse(confirm(.0, support))
        self.assertFalse(confirm(.15, np.array([8, 8, 6, 0])))

    def test_empty_surface_does_not_hallucinate_a_pad(self):
        photos = np.zeros((6, 251, 251), np.float32)
        photos[:, :65] = np.nan
        result = rectangle(photos, [0., 0., .73])
        support = (sides(photos, [0., 0., .73], result["rect"]) >= .55).sum(0)
        self.assertFalse(confirm(.3, support))
        self.assertEqual(result["quality"], 0.)

    def test_repeated_views_cannot_outvote_independent_support(self):
        rig = Rig(100, 100, 100)
        downward = np.diag([1., -1., -1., 1.])
        downward[2, 3] = 1.7
        views = {i: downward for i in range(5)}

        def box(x, confidence):
            return dict(label="anchor", score=confidence, box_xyxy=[x-6, 40, x+6, 60])

        hits = {i: [box(70, .96)]*3 if i < 2 else [box(30, .28)] for i in views}
        records = seeds(hits, rig, .7, views, "anchor", .25)
        self.assertEqual(len(records), 1)
        np.testing.assert_allclose(records[0]["center"], [-.2, 0., .7])
        self.assertCountEqual(records[0]["frames"], [2, 3, 4])

    def test_verification_checks_rotation_height_and_overlap(self):
        xyz = np.array([[0., 0., .75], [.15, 0., .75], [0., .15, .75], [0., 0., .81]])
        regions = [dict(rect=[0., 0., .20, .05, 90.], quality=.9),
                   dict(rect=[0., 0., .20, .05, 0.], quality=.3)]
        np.testing.assert_array_equal(assign_regions(xyz, regions, .75), [1, 2, 1, 0])

    def test_empty_negative_scenes_keep_false_positives(self):
        score = score_region(np.array([[500, 11], [3000, 12]]), np.array([5, 6]), ["SM_Keyboard"])
        self.assertEqual((score["targets"], score["visible"], score["false"]), (0, 1, 23))
        self.assertIsNone(score["iou"])
        cases = score_region(np.array([[1, 1200], [0, 1100]]), np.array([5, 6]), ["SM_MousePad"])
        self.assertEqual(cases["hits"], 0)
        self.assertAlmostEqual(cases["iou"], 1100 / 2300)


class ScaleValidationTests(unittest.TestCase):
    def test_holdout_contains_whole_scans_no_other_sensor_or_truth(self):
        keys = [str(i*3) for i in range(17)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"laser").mkdir()
            atomic_write_json(root/"training.json", dict(keys=keys))
            for key in keys:
                np.savez(root/"laser"/(key+".npz"), xyz=np.eye(3))
            split_laser_files(root, root/"parts")
            a, b = split_scans(keys)
            self.assertEqual(b, ["12", "36"])
            self.assertEqual(set(a) | set(b), set(keys))
            self.assertFalse(set(a) & set(b))
            for name, ids in (("build", a), ("check", b)):
                part = root/"parts"/name
                self.assertEqual({v.name for v in part.iterdir()}, {"laser", "training.json"})
                self.assertEqual({v.stem for v in (part/"laser").glob("*.npz")}, set(ids))
                for key in ids:
                    self.assertTrue((part/"laser"/(key+".npz")).samefile(root/"laser"/(key+".npz")))
        with self.assertRaises(ValueError):
            split_scans(keys[:3])

    def test_beam_scoring_retains_origins_counts_misses_and_outside_blockers(self):
        ends = np.array([[.5, 0., 1.], [.1, 0., 1.2], [.2, 0., 4.]])
        origins = ends.copy()
        origins[:, 2] = .1
        region = np.array([[-1., -1., 0.], [1., 1., 2.]])
        case = self

        class Probe:
            def cast(self, pose, rays, offsets):
                case.assertIs(offsets, origins)
                np.testing.assert_allclose(rays, np.tile([0., 0., 1.], (3, 1)))
                return np.array([.9, 0., 1.6]), np.array([2, -1, 4]), None

        errors, count, blocked = compare_beams(Probe(), np.eye(4), ends, origins, region)
        self.assertEqual((count, blocked), (2, 1))
        np.testing.assert_allclose(errors, [0.], atol=1.e-12)
        self.assertEqual(scores(errors, count)["ok10"], .5)


class ObservationTests(unittest.TestCase):
    def test_train_and_test_are_distinct_even_at_loop_end(self):
        groups = ("chair", "dark", "lounge", "library", "reverse", "revisit",
                  "flat_hidden", "flat_open", "socket_hidden", "socket_open",
                  "seat", "leaves", "table", "desks")
        routes = {key: plan(key)["views"] for key in groups}
        self.assertEqual(routes["dark"], routes["chair"])
        self.assertEqual(routes["flat_hidden"], routes["socket_open"])
        train, held = set(), set()
        for route in routes.values():
            self.assertEqual(route[0]["split"], "train")
            self.assertEqual(route[-1]["split"], "test")
            for row in route:
                key = tuple(row["eye"]+row["target"])
                (train if row["split"] == "train" else held).add(key)
        self.assertFalse(train & held)

    def test_desks_have_repeated_exposure_positions_without_leaking_test_cameras(self):
        continuous = plan("aisle")
        records = plan("desks")
        start = [v for v in records["views"] if v["split"] == "train"]
        self.assertEqual(len(start), 253)
        self.assertEqual(len(records["views"])-len(start), 60)
        self.assertEqual([v for v in continuous["views"] if v["split"] == "test"], [])
        self.assertEqual(start, continuous["views"][::continuous["ticks_per_scan"]])
        self.assertEqual(start[0], start[-1])
        self.assertEqual(continuous["region"], records["region"])

    def test_sector_keeps_unseen_side_out_of_pose_estimation(self):
        for scene in ("seat", "table", "leaves"):
            views = plan(scene)["views"]
            front = np.array([v["eye"] for v in views if v["split"] == "train"])
            back = np.array([v["eye"] for v in views if v["split"] == "test"])
            self.assertEqual((len(front), len(back)), (81, 36))
            self.assertTrue(np.all(front[:, 1] > 0.))
            self.assertEqual(np.sum(back[:, 1] < 0.), 18)
            span = np.arctan2(front[:, 0]+11., front[:, 1])
            self.assertLess(np.abs(span).max(), np.radians(55.1))
            self.assertGreater(np.ptp(span), np.radians(109.))

    def test_coverage_orders_complementary_views_before_redundant_ones(self):
        from scipy.sparse import csr_matrix
        q = csr_matrix([[.8, .8, .0], [.8, .8, .0], [.0, .0, .78], [.0, .0, .0]])
        picks = marginal_order(q, 4)
        self.assertEqual([i for i, _ in picks], [0, 2, 1, 3])
        self.assertAlmostEqual(sum(v for _, v in picks), float((-np.expm1(-q.sum(axis=0))).sum()), places=6)
        self.assertAlmostEqual(q[0, 0], .8)
        variants = dict(selections(q, 2, [19, 31, 73]))
        self.assertEqual(len(variants), 5)
        for ids in variants.values():
            self.assertEqual(len(np.unique(ids)), 2)
            self.assertTrue(np.all(np.diff(ids) > 0))
        with self.assertRaises(ValueError):
            list(selections(q, 5, []))

    def test_distributed_coverage_requires_one_frame_per_time_slot(self):
        from scipy.sparse import csr_matrix
        q = csr_matrix([[.8, .8, .0], [.8, .8, .0], [.0, .0, .1], [.0, .0, .01]])
        self.assertEqual([i for i, _ in marginal_order(q, 2)], [0, 1])
        np.testing.assert_array_equal(distributed(q, 2), [0, 2])
        np.testing.assert_array_equal(distributed(q, 4), [0, 1, 2, 3])

    def test_reader_operates_without_reference_trajectories_or_labels(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            keys = [f"{i:04d}" for i in range(16)]
            atomic_write_json(root/"training.json", dict(calibration=[4, 2, 3], keys=keys,
                              region=[[0, 0, 0], [1, 1, 1]], anchor=np.eye(4).tolist()))
            reader = Training.open(root, "sparse")
            self.assertEqual(reader.keys, tuple(keys[::4]))
            self.assertNotIn("0005", Training.open(root, "outage").keys)
            self.assertEqual(len(Training.open(root).keys), 16)

    def test_complementary_budget_does_not_alias_numeric_keys(self):
        keys = tuple(f"{i:04d}" for i in range(301))
        matched = list(select(keys, keys, True))
        full = list(select(keys, keys, False))
        self.assertEqual(len(matched), 301)
        self.assertEqual(len(set(int(dest) for _, _, dest in full)), 602)
        self.assertEqual(sorted(k for _, k, _ in matched), list(keys))
        self.assertTrue(set(matched).issubset(set(full)))

    def test_projection_centers_and_laser_axes(self):
        rig = Rig(12, 8, 6.)
        yy, xx = np.mgrid[:8:2, :12:2]
        expected = np.column_stack([xx.ravel()+.5, yy.ravel()+.5])
        p = rig.rays(2).reshape(-1, 3)
        np.testing.assert_allclose(rig.camera.project(p), expected, atol=1.e-6)
        np.testing.assert_array_equal(p[:, 2], 1.)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/"laser").mkdir()
            np.savez(root/"laser/0012.npz", xyz=np.array([[3., 1., 2.]]))
            np.testing.assert_array_equal(read_laser(root, "0012"), [[-1., -2., 3.]])

    def test_capture_index_cannot_identify_pulses_across_missing_returns(self):
        a = dict(offset=np.array([1, 3, 5]), channel=np.array([2, 4, 6]))
        b = dict(offset=np.array([1, 5]), channel=np.array([2, 6]))
        _, i, j = np.intersect1d(pulse_ids(a), pulse_ids(b), return_indices=True)
        np.testing.assert_array_equal(i, [0, 2])
        np.testing.assert_array_equal(j, [0, 1])
        with self.assertRaises(ValueError):
            pulse_ids(dict(offset=np.array([1, 1]), channel=np.array([2, 2])))

    def test_noise_replay_and_missing_measurement(self):
        z = np.ones((48, 48), np.float32)
        z[:3] = 0.
        a = perturb_depth(z, 19, "0001")
        np.testing.assert_array_equal(a, perturb_depth(z, 19, "0001"))
        self.assertFalse(np.array_equal(a, perturb_depth(z, 19, "0002")))
        self.assertFalse(a[:3].any())
        self.assertTrue((z[3:] == 1.).all())


class MovingObservationTests(unittest.TestCase):
    def test_sweeps_keep_the_stationary_exposure_grid(self):
        for moving, previous, step in [("brisk", "lounge", 6), ("walk", "lounge", 12), ("tour", "library", 6)]:
            spec = plan(moving)
            train = [v for v in plan(previous)["views"] if v["split"] == "train"]
            self.assertEqual(spec["views"][::step], train)
            self.assertEqual(spec["ticks_per_scan"], 6)

    def test_fast_loop_samples_the_same_path_with_half_the_exposures(self):
        self.assertEqual(plan("sprint")["views"][::6], plan("brisk")["views"][::12])

    def test_missing_rotation_only_compensates_current_scan(self):
        stamps = np.asarray([0, 200_000_000], dtype=np.int64)
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1] = se3_exp(np.array([0., 0., 0., 0., 0., .6]))
        poses[1, 0, 3] = .4
        path = sweep_path(poses, stamps, 1, 100_000_000, 200_000_000, 0)
        self.assertAlmostEqual(path[0][1][0, 3], .2)
        self.assertAlmostEqual(path[0][1][0, 0], np.cos(.3))
        np.testing.assert_allclose(path[1][1], poses[1])

    def test_alignment_preserves_source_and_moving_baseline(self):
        packet = dict(xyz=np.array([[2., 0., 0.]]*3), raw_index=np.array([0, 3, 4]),
                      offset=np.array([0, 50_000_000, 99_999_999], np.uint32))
        first, last = np.eye(4), np.eye(4)
        last[0, 3] = .12
        start, end = 1_000_000_000, 1_100_000_000
        path = [(start, first), (end, last)]
        value = align_packet("0011", packet, end, (start, 6), path)
        np.testing.assert_array_equal(value.source_indices, packet["raw_index"])
        np.testing.assert_array_equal(value.point_time_offsets_ns, [-100_000_000, -50_000_000, -1])
        np.testing.assert_allclose(value.ray_origins_lidar[:, 1], [.12, .06, 0.], atol=2.e-8)
        np.testing.assert_allclose(value.points_lidar-value.ray_origins_lidar, packet["xyz"])
        with self.assertRaises(ValueError):
            align_packet("0011", dict(**packet, ray_source="deskewed"), end, (start, 6), path)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/"laser").mkdir()
            np.savez(root/"laser/0011.npz", xyz=value.points_lidar, origins=value.ray_origins_lidar,
                     ray_source=value.ray_source)
            pts, origin = read_beams(root, "0011")
            np.testing.assert_allclose(origin[:, 0], [-.12, -.06, 0.], atol=2.e-8)
            np.testing.assert_allclose(pts-origin, [[0., 0., 2.]]*3)

    def test_local_curve_handles_first_and_last_interval_without_loop_assumption(self):
        stamps = 1_000_000_000 + np.arange(19, dtype=np.int64)*100_000_000
        poses = np.repeat(np.eye(4)[None], len(stamps), axis=0)
        x = stamps/1.e9-1.
        poses[:, 1, 3] = x+.3*x*x
        poses[:, :3, :3] = [se3_exp(np.array([0., 0., 0., 0., 0., t*.57]))[:3, :3] for t in x]
        for i in [1, 9, 18]:
            path = sweep_path(poses, stamps, i, int(stamps[i-1]), int(stamps[i]), 13)
            self.assertEqual([path[0][0], path[-1][0]], [stamps[i-1], stamps[i]])
            np.testing.assert_allclose(path[0][1], poses[i-1], atol=1.e-10)
            np.testing.assert_allclose(path[-1][1], poses[i], atol=1.e-10)
            t = x[i]-.05
            self.assertAlmostEqual(path[3][1][1, 3], t+.3*t*t)

    def test_moving_mesh_and_fixed_image_have_opposite_perturbations(self):
        pts = np.array([[.5, .12, 3.], [.6, -.5, 1.2]])
        normals = np.array([[.7, .1, -.3], [-.9, .23, 0.]])
        grad = np.array([[.02, -.03], [-.14, .1]])
        expected = [plane_rows(pts, normals), image_rows(pts, grad, 604.)]

        def evaluate(delta):
            motion = se3_exp(delta)
            a = transform_points(motion, pts)
            b = transform_points(inverse_transform(motion), pts)
            return np.array([(a*normals).sum(1), (grad*b[:, :2]/b[:, 2:]).sum(1)*604.])

        numerical = np.stack([(evaluate(dx)-evaluate(-dx))/(2.e-6) for dx in 1.e-6*np.eye(6)], axis=2)
        np.testing.assert_allclose(expected, numerical, atol=1.e-7)

    def test_map_feedback_preserves_local_translation_after_a_turn(self):
        last = se3_exp([.4, .8, .3, .2, 0., .8])
        start = se3_exp([3., 1., .7, -.3, .5, .8])
        relative = se3_exp([.33, 0., .04, .3, .1, -.1])
        np.testing.assert_allclose(propagate(last, start, start@relative), last@relative, atol=1.e-12)


class RevisitTests(unittest.TestCase):
    @staticmethod
    def row(a, b, x):
        """构造一条沿横轴平移的复访配准记录。"""
        pose = np.eye(4)
        pose[0, 3] = x
        return dict(a=a, b=b, fitness=.8, rms=.004, map_from_local=pose.tolist())

    def test_repeat_support_cannot_reuse_either_frame(self):
        for same in ([self.row(i, 4, 0.) for i in range(5)], [self.row(4, i, 0.) for i in range(5)]):
            self.assertEqual(consensus(same), [])
        self.assertEqual(consensus([]), [])

    def test_incompatible_tied_transforms_are_not_resolved_by_arrival_order(self):
        rows = [self.row(i, i+5, .001*i) for i in range(3)]
        ids = consensus(rows)
        self.assertEqual(set(ids), {0, 1, 2})
        np.testing.assert_allclose(mean_transform(rows, ids)[:3, 3], [.001, 0., 0.])
        other = [self.row(i+3, i+9, 1.0) for i in range(3)]
        self.assertEqual(consensus(rows+other), [])
        self.assertEqual(consensus(other+rows), [])


class GeometryTests(unittest.TestCase):
    def test_total_denominator_keeps_holes_and_wrong_side(self):
        data = scores(np.array([.001, .025, -.071]), 5)
        self.assertAlmostEqual(data["coverage"], .6)
        self.assertAlmostEqual(data["ok10"], .2)
        self.assertAlmostEqual(data["front30"], .2)
        self.assertEqual(scores(np.empty(0), 4)["ok10"], 0.)

    def test_shared_vertices_do_not_connect_nearby_disjoint_sheets(self):
        v = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]])
        f = np.array([[0, 1, 2], [1, 3, 2]])
        mesh = compact(np.vstack([v, v+[0., 0., .002]]), np.vstack([f, f+4]), 2)
        i, j = adjacent(mesh)
        self.assertEqual(len(i), 10)
        self.assertTrue(((i < 4) == (j < 4)).all())
        coarse = smooth(mesh)
        np.testing.assert_allclose(coarse.vertices[:, 2], mesh.vertices[:, 2])
        np.testing.assert_array_equal(mesh.faces, coarse.faces)

    def test_completion_requires_distinct_views_for_free_space_conflicts(self):
        from types import SimpleNamespace

        v = np.array([[-.2, -.2, 1.], [.2, -.2, 1.], [0., .2, 1.]])
        mesh = compact(np.vstack([v, v+[0., 0., 1.5]]), np.array([[0, 1, 2], [3, 4, 5]]), 1)
        depth = np.full((8, 12), 2., np.float32)
        train = SimpleNamespace(keys=["first", "second"], rig=Rig(12, 8, 6.),
                                depth=lambda key, seed: depth)
        one = filter_generated(train, [np.eye(4)], 19, mesh)
        self.assertEqual(one.num_faces, 2)
        moved = np.eye(4)
        moved[0, 3] = .1
        both = filter_generated(train, [np.eye(4), moved], 19, mesh)
        np.testing.assert_array_equal(both.faces, [[3, 4, 5]])
        self.assertEqual(mesh.num_faces, 2)
        depth[:] = 0.
        self.assertEqual(filter_generated(train, [np.eye(4), moved], 19, mesh).num_faces, 2)

    def test_patch_has_one_closed_boundary(self):
        inside = np.array([[0, 1, 2], [2, 3, 0]])
        side = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]])
        self.assertEqual(set(outline(side, inside)), {0, 1, 2, 3})
        with self.assertRaises(ValueError):
            outline(side[:-1], inside)
        n = np.array([.03, .01, 1.])
        points = flat((n, -.45), np.array([[0., 0.], [1., 2.]]))
        np.testing.assert_allclose(points @ n, .45)

    def test_repeated_uprights_are_not_joined_to_isolated_column(self):
        x, z = np.meshgrid(np.linspace(.2, .30, 36), np.linspace(.35, 2.4, 24))
        pts = np.vstack([np.column_stack((x.ravel(), np.full(x.size, y), z.ravel()))
                         for y in [.24, .33, .42, .51, 1.12]])
        result = strips(pts, np.array([[0., 0., 0.], [1., 1.4, 3.]]), .006)
        self.assertEqual(len(result), 4)
        v, f = tessellate(result, .025)
        self.assertTrue(np.all(np.ptp(v[f][:, :, 1], axis=1) < 1.e-6))
        self.assertLess(v[:, 1].max(), .7)


class InstanceTests(unittest.TestCase):
    def test_no_categories_keeps_unknown(self):
        labels, prob = classify([], np.zeros((0, 3)), np.ones(3), np.ones(3, bool))
        self.assertEqual(labels.tolist(), ["", "", ""])
        self.assertFalse(prob.any())
        masks = membership([], 3)
        ids = associate(masks, membership([np.arange(3)], 3), [], np.array([], str))
        assigned, names, members = resolve(ids, masks, np.empty(0), [], np.ones(3),
                                           np.zeros((3, 3)), np.ones(3, bool))
        self.assertFalse(assigned.any())
        self.assertEqual(names, ["unknown"])
        self.assertEqual(members, [[]])

    def test_two_covisible_instances_cannot_merge_through_a_bridge(self):
        masks = membership([np.arange(10), np.arange(10, 20), np.arange(20)], 20)
        known = membership([np.arange(20), np.arange(20)], 20)
        groups = associate(masks, known, np.array([0, 0, 1]), np.array(["chair"]*3))
        self.assertNotEqual(groups[0], groups[1])
        self.assertIn(groups[2], groups[:2])

    def test_overlapping_pot_and_plant_keep_part_ids(self):
        points = np.array([[x, y, z] for x in range(3) for y in range(3) for z in range(2)], dtype=float)
        v = np.vstack([points, points+[0., 0., 1.02], points+[4., 0., 0.]])
        labels, _, parts = attach(v, np.repeat([1, 2, 3], len(points)), ["", "vase", "potted plant", "vase"])
        self.assertEqual(labels[0], labels[len(points)])
        self.assertNotEqual(labels[0], labels[-1])
        self.assertIn([1, 2], parts)

    def test_component_cannot_cancel_a_same_view_exclusion(self):
        block = np.array([[x, y, z] for x in range(3) for y in range(3) for z in range(2)], dtype=float)
        xyz = np.vstack([block, block+[.3, 0., 0.], block+[.6, 0., 0.]])
        ids = np.repeat([1, 2, 3], len(block))
        categories = ["", "chair", "chair", "chair"]
        _, _, merged = attach(xyz, ids, categories)
        self.assertEqual(merged, [[1, 2, 3]])
        labels, _, parts = attach(xyz, ids, categories, [[], [7, 12], [14], [7, 18]])
        self.assertNotEqual(labels[0], labels[-1])
        self.assertEqual(len(parts), 2)

    def test_repeated_exclusion_counts_distinct_views(self):
        box = np.array([[x, y, z] for x in range(2) for y in range(2) for z in range(2)], dtype=float)
        xyz = np.vstack([box, box+[.15, 0., 0.], box+[.30, 0., 0.]])
        ids = np.repeat([1, 2, 3], len(box))
        categories = ["", "chair", "chair", "chair"]
        history = [[], [2, 3, 4], [7], [2, 2, 3]]
        _, _, parts = attach(xyz, ids, categories, history, min_separate=3)
        self.assertEqual(parts, [[1, 2, 3]])
        history[-1].append(4)
        labels, _, parts = attach(xyz, ids, categories, history, min_separate=3)
        self.assertNotEqual(labels[0], labels[-1])
        self.assertEqual(len(parts), 2)

    def test_audit_keeps_rejected_assets_in_prediction_denominator(self):
        names, lut = object_lookup({"/Root/SM_Floor7": 1, "/Root/SM_Book1/cover": 2,
                                    "/Root/SM_Book1/body": 3, "/Root/SM_Chair4": 4, "/Root/SM_Desk": 5})
        self.assertEqual(lut.tolist(), [0, 0, 1, 1, 2, 3])
        hist = np.array([[0, 0], [0, 1000], [0, 999], [0, 1001]])
        result = subtotal(hist, np.array([3, 3, 3, 2]), names, ["unknown", "book"])
        self.assertEqual(result["targets"], 1)
        self.assertEqual(result["strata"]["books"]["matched"], 0)
        self.assertAlmostEqual(result["mean_iou"], 1/3)

    def test_one_prediction_cannot_get_credit_for_two_objects(self):
        table = np.array([[0, 0], [0, 35], [0, 65]])
        result = one_assignment(table, ["left", "right"], ["unknown", "chair"])
        self.assertEqual(result["matched_half"], 1)
        self.assertAlmostEqual(result["mean_iou"], .325)


class TextureTests(unittest.TestCase):
    def test_packing_preserves_samples_and_does_not_color_misses(self):
        rng = np.random.default_rng(83)
        image = rng.integers(0, 255, (10, 10, 3), dtype=np.uint8)
        corner = np.array([[0, 0], [1, 0], [0, 1]])*2+1.5
        offsets = np.array([[0, 0], [0, 5], [5, 0], [5, 5]])
        uv = ((corner[None]+offsets[:, None])/10.).astype(np.float32)
        packed, remap = rearrange(image, uv)
        face = np.array([0, 1, 2, 3, -1])
        bary = np.broadcast_to([.25, .25, .5], (5, 3))
        expected = texture_lookup(image, uv, face, bary, (5, 1))
        actual = texture_lookup(packed, remap, face, bary, (5, 1))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[-1], 0)

    def test_display_sheet_preserves_center_plane_and_reverses_uv(self):
        pts = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        norm = np.tile([1., 0., 0.], (3, 1))
        tri = np.array([[0, 1, 2]])
        uv = pts[tri][:, :, 1:]
        v, n, f, tex = display_sheets(pts, norm, tri, uv, .0001)
        np.testing.assert_array_equal((v[:3]+v[3:])*.5, pts)
        np.testing.assert_allclose(v[:3]-v[3:], .0002*norm)
        np.testing.assert_array_equal(n[:3], -n[3:])
        np.testing.assert_array_equal(f, [[0, 1, 2], [5, 4, 3]])
        np.testing.assert_array_equal(tex, v[f][:, :, 1:])
        np.testing.assert_array_equal(tri, [[0, 1, 2]])

    def test_response_requires_visible_card(self):
        data = np.zeros((720, 960, 3), np.uint8)
        with self.assertRaises(ValueError):
            estimate(data, data)


class SurfaceSafetyTests(unittest.TestCase):
    def test_seed_vote_forbids_duplicate_runs_or_different_measurements(self):
        rows = [dict(seed=i, image="same", weights="model", measured="original", depth_seed=19)
                for i in (12345, 31, 73)]
        check_inputs(rows, "original")
        for key, value in (("seed", 31), ("image", "different"), ("measured", "changed"),
                           ("depth_seed", 79), ("weights", "other")):
            with self.assertRaises(ValueError):
                check_inputs([*rows[:2], dict(rows[2], **{key: value})], "original")

    def test_seed_vote_rejects_orthogonal_or_far_surface(self):
        class Peer:
            mesh = TriangleMesh(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                                np.array([[0, 1, 2], [0, 3, 1]]), np.zeros((4, 3), np.uint8))

            def trace(self, origin, ray):
                # 头两个点分别从正、反方向命中。第三个在折角，第四个距离过远，末尾完全没有命中。
                front = ray[0, 2] > 0
                return (np.array([.015, .009, .01, .04, 0.]),
                        np.array([0 if front else -1, -1 if front else 0, 1, 0, -1]), None)

        d = np.tile([0., 0., 1.], (5, 1))
        np.testing.assert_array_equal(agrees(np.zeros_like(d), d, Peer()), [True, True, False, False, False])

    def test_cumulative_displacement_does_not_reverse_a_shared_triangle(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        f = np.array([[0, 1, 2], [2, 3, 0]])
        color = np.zeros_like(v, dtype=np.uint8)
        changed = v.copy()
        changed[2] = [-1., 1., .3]
        candidate, audit = admissible(TriangleMesh(v, f, color), TriangleMesh(changed, f, color))
        self.assertEqual(audit["flipped_before"], 1)
        np.testing.assert_array_equal(candidate.faces, f)
        self.assertTrue((areas(candidate.vertices, f)[:, 2] > 0.).all())
        self.assertEqual(changed[2, 0], -1.)
        with self.assertRaises(ValueError):
            admissible(TriangleMesh(v, f, color), TriangleMesh(v, f[::-1], color))

    def test_view_selection_wraps_azimuth_and_prefers_sensor_height(self):
        angles = np.array([150., -179., 178.])
        heights = np.array([.75, .75, 1.1])
        self.assertEqual(choose_camera(angles, heights, 179., .75), 1)

    def test_inferred_overlap_is_kept_separate_from_measured_faces(self):
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        base = TriangleMesh(tri, np.array([[0, 1, 2]]), np.zeros_like(tri, dtype=np.uint8))
        prior = TriangleMesh(np.vstack([tri+[0., 0., .002], tri+[0., 0., .05]]),
                             np.array([[0, 1, 2], [3, 4, 5]]), np.zeros((6, 3), np.uint8))
        selected = separate(base, prior)
        np.testing.assert_array_equal(selected.faces, [[3, 4, 5]])
        self.assertEqual(base.num_faces, 1)
        self.assertEqual(prior.num_faces, 2)


class PhysicsTests(unittest.TestCase):
    def test_leveling_preserves_the_carpet_edge_slope_and_missing_support(self):
        xy = np.array([[0, 0], [1., 0], [1., 1.], [0, 1.]])
        z = np.array([0., .0001, -.0002, .0001])
        xyz = np.concatenate([np.column_stack([xy+[k*2, 0.], height])
                              for k, height in enumerate([z, z+.015, z+xy[:, 0]*.45])])
        faces = np.concatenate([np.array([[0, 1, 2], [2, 3, 0]])+i*4 for i in range(3)])
        mesh = TriangleMesh(xyz.copy(), faces, np.full((len(xyz), 3), 125, np.uint8))
        corrected, params = level_mesh(mesh, -.05)
        self.assertEqual(params["vertices"], [4, 4])
        self.assertEqual(np.ptp(corrected.vertices[:4, 2]), 0.)
        self.assertAlmostEqual(corrected.vertices[4, 2]-corrected.vertices[0, 2], .015, places=5)
        np.testing.assert_array_equal(corrected.vertices[8:], mesh.vertices[8:])
        np.testing.assert_array_equal(mesh.vertices, xyz)
        np.testing.assert_array_equal(corrected.faces, faces)

    def test_unmeasured_floor_does_not_connect_or_count_as_false_clear(self):
        y, x = np.mgrid[:2, :5]
        grid = dict(height=np.zeros_like(x, float), occupied=np.zeros((2, 5, 2), bool),
                    xy=np.stack([x, y], axis=2), radius=.1, levels=np.array([.12, .25]))
        grid["occupied"][:, 2, 1] = True
        actual = component(grid, np.zeros(2))
        self.assertEqual(actual.sum(), 4)
        guess = dict(grid, height=grid["height"].copy(), occupied=np.zeros_like(grid["occupied"]))
        guess["height"][:, 2] = np.nan
        self.assertEqual(component(guess, np.zeros(2)).sum(), 4)
        self.assertFalse(component(guess, [2., 0.]).any())
        stats = compare(grid, guess)
        self.assertEqual((stats["unknown"], stats["false_clear"], stats["within10"]), (2, 0, 8))
        guess["height"][0, 2] = 0.
        self.assertEqual(compare(grid, guess)["false_clear"], 1)

    def test_endpoint_agreement_differs_from_stillness(self):
        src = dict(time=np.array([0., 2.]), start=np.array([[0., 0., .2], [1., 1., .2]]),
                   indices=np.array([[0, 0], [1, 1]]), xyz=np.array([[[.05, 0., .03], [1., 1., .03]]]))
        self.assertEqual(balls(src, src)["side30"], 1)
        self.assertEqual(balls(src, src)["final30"], 2)
        dst = dict(src, xyz=np.array([[[0., 0., .03], [1., 1., -.12]]]))
        self.assertEqual(balls(src, dst)["final30"], 0)
        self.assertEqual(balls(src, dst)["falls"], 1)
        with self.assertRaises(ValueError):
            balls(src, dict(dst, start=dst["start"]+.001))


if __name__ == "__main__":
    unittest.main()
