"""原生测量进入机器人重建时的相位、坐标、首扫与位姿图约束。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.dynanav.observer_parameters import observer_parameters

_ROOT = Path(__file__).resolve().parents[2]/"experiments"
sys.path[:0] = [str(_ROOT/name) for name in ("isaac-robot-reconstruction", "isaac-surface-reconstruction")]
try:
    import assessment
    import join_visits
    import surface_revisit
    from camera_poses import exposures, segment_poses
    from join_visits import select_keys
    from visit_regions import strata_by_position
    from exposure_scan import prepare
    from map_refine import odometry_edges
    from sweep_alignment import align_packet, sweep_path
    from initial_motion import before_first
    from inertial_support import reconcile, smooth_motion
    from inertial_gap import interpolate_one
    from observations import read_beams
    from rebuild import prepare_surveys
    from render_clock import align, at_render_knots, wire_ticks
    from robot_stream import distributed, measured_poses, propagate, write_beams
    from shutter import convert_depth, exposure_pose
    from transfer_views import transfer
finally:
    del sys.path[:2]


def movement(times):
    """按纳秒时间生成具有固定线速度和偏航角速度的位姿。"""
    seconds = np.asarray(times)*1.e-9
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(np.column_stack([seconds*0., seconds*0., seconds*.55])).as_matrix()
    poses[:, 0, 3] = seconds*.42
    return poses


class RecordedInertialGapTests(unittest.TestCase):
    def setUp(self):
        """准备带有可控惯性缺口的记录。"""
        self.clock = np.array([20, 25, 30, 35, 40], np.int64)*1_000_000
        self.clock[2] += 1400
        self.samples = np.arange(30, dtype=float).reshape(5, 6)

    def test_one_internal_sample_uses_actual_clock_and_preserves_received_samples(self):
        ids = [0, 1, 3, 4]
        raw = self.samples[ids]
        dense, i = interpolate_one(self.clock, self.clock[ids], raw)
        self.assertEqual(i, 2)
        np.testing.assert_array_equal(dense[ids], self.samples[ids])
        np.testing.assert_array_equal(raw, self.samples[ids])
        np.testing.assert_allclose(dense[i], self.samples[1]+.50014*(self.samples[3]-self.samples[1]))

    def test_no_guess_for_ambiguous_clock_and_missing_endpoints(self):
        t = self.clock
        for ix in ([1, 2, 3, 4], [0, 1, 2, 3], [0, 3, 4], [0, 1, 1, 4], [0, 2, 1, 4], range(5)):
            with self.subTest(indices=ix), self.assertRaises(ValueError):
                interpolate_one(t, t[ix], self.samples[ix])
        for broken in (np.delete(t, 2), t[[0, 1, 1, 3, 4]]):
            with self.assertRaises(ValueError):
                interpolate_one(broken, np.delete(broken, 1), self.samples[:len(broken)-1])


class ObserverParameterTests(unittest.TestCase):
    def parse(self, params):
        """使用待测参数构建观测进程的解析结果。"""
        with tempfile.TemporaryDirectory() as path:
            file = Path(path)/"observer.yaml"
            file.write_text(json.dumps({"/**": {"ros__parameters": params}}))
            return observer_parameters(file, "livo", {"common": {"same_pair_vio_handoff": True}},
                                       {"extrin_calib": {"imu_time_offset": .015}}, True)

    def test_nested_and_flat_overrides_keep_sensor_contract(self):
        config = self.parse({"backend": {"snapshot_directory": "frames", "reconstruction_frames": 18},
                             "common.complete_scan_watermark": True, "common.same_pair_vio_handoff": False,
                             "extrin_calib.imu_time_offset": .03, "publish.post_vio_odometry_en": False})
        self.assertEqual(config.conflicts, ["extrin_calib.imu_time_offset", "publish.post_vio_odometry_en"])
        self.assertTrue(config.watermark)
        self.assertFalse(config.handoff)
        self.assertEqual(config.reconstruction_frames, 18)
        self.assertEqual(config.archive_errors(b"backend.reconstruction_frames"), [])

    def test_archive_needs_new_core_and_an_independent_destination(self):
        self.assertEqual(self.parse({}).archive_errors(b""), [])
        config = self.parse({"backend.reconstruction_frames": 4})
        self.assertTrue(config.handoff)
        self.assertEqual(len(config.archive_errors(b"")), 2)
        self.assertIn("snapshot_directory", config.archive_errors(b"backend.reconstruction_frames")[0])
        self.assertIn("Rebuild", self.parse({"backend.snapshot_directory": "frames",
                                             "backend.reconstruction_frames": 5}).archive_errors(b"")[0])

    def test_reject_invalid_frame_budget_and_handoff_types(self):
        for value in (False, 1.5, -1, "15"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.parse({"backend.reconstruction_frames": value})
        with self.assertRaises(ValueError):
            self.parse({"common.same_pair_vio_handoff": 1})


class PhysicalSamplingTests(unittest.TestCase):
    def test_end_ticks_only_absorb_timestamp_rounding(self):
        stamps = np.array([100000000, 199999999, 300000001])
        np.testing.assert_array_equal(wire_ticks(stamps), [100000000, 200000000, 300000000])
        with self.assertRaises(ValueError):
            wire_ticks(stamps+3000000)
        for bad in (stamps[[0, 2]], stamps[[0, 1, 1, 2]], stamps[::-1]):
            with self.assertRaises(ValueError):
                wire_ticks(bad)

    def test_camera_epoch_is_distinct_from_depth_axis(self):
        cameras = movement([15000000, 115000000])
        optical = exposure_pose(cameras, 1)
        self.assertAlmostEqual(optical[0, 3], .042)
        self.assertAlmostEqual(Rotation.from_matrix(optical[:3, :3]).as_rotvec()[2], .055)
        readout = cameras[-1].copy()
        readout[:3, :3] = Rotation.from_euler("y", .036).as_matrix()
        readout[2, 3] = .017
        rays = np.array([[[.5, -.3, 1.], [-.7, .21, 1.], [0., 0., 1.]]])
        known = np.array([[2., 5., 0.]])
        xyz = transform_points(optical, rays*known[..., None])
        raw = transform_points(np.linalg.inv(readout), xyz)[..., 2]
        raw[0, -1] = 0.
        self.assertGreater(np.max(np.abs(raw-known)), .02)
        np.testing.assert_allclose(convert_depth(raw, rays, optical, readout), known, atol=1.e-6)

    def test_imu_reconstructs_motion_before_first_snapshot(self):
        stamps = np.arange(0, 1100000000, 5000000)
        raw = np.tile([0., 0., .55, 0., 0., 9.81], (len(stamps), 1))
        base = np.arange(300000000, 1000000000, 100000000)
        moments = base+15000000
        knots = at_render_knots(base, movement(base), stamps, raw, 15000000)
        np.testing.assert_allclose(knots, movement(moments), atol=1.e-8)
        before = before_first(moments, knots, stamps, raw)
        np.testing.assert_allclose(before, movement([115000000, 215000000]), atol=1.e-8)
        fixed = smooth_motion(moments, knots, stamps, raw)
        np.testing.assert_allclose(fixed, knots, atol=1.e-8)
        with self.assertRaises(ValueError):
            before_first(moments, knots, stamps[25:], raw[25:])
        with self.assertRaises(ValueError):
            smooth_motion(moments, knots, np.delete(stamps, 70), np.delete(raw, 70, 0))
        with self.assertRaises(ValueError):
            at_render_knots(base, movement(base), np.delete(stamps, 71), np.delete(raw, 71, 0), 15000000)
        with self.assertRaises(ValueError):
            smooth_motion(moments, knots, stamps[:-60], raw[:-60])

    def test_first_sweep_has_beam_origins_and_is_corrected_once(self):
        ticks = np.array([315000000, 415000000])
        history = movement([115000000, 215000000])
        lever = np.array([-.02, .01, .26])
        points = np.array([[1., 0., .2], [2., 1., .3], [1., .1, -.6]])
        packet = dict(t=np.array([0, 15000000, 99000000], np.uint32), xyz=points,
                      start=200000000, frame_start=215000000)
        result = align(packet, 0, ticks, movement(ticks), lever, history)
        np.testing.assert_array_equal(result.point_time_offsets_ns, [-115000000, -100000000, -16000000])
        np.testing.assert_array_equal(result.source_indices, np.arange(3))
        relative = np.linalg.inv(movement(ticks)[0]) @ movement([200000000, 215000000, 299000000])
        for j, matrix in enumerate(relative):
            np.testing.assert_allclose(result.ray_origins_lidar[j], transform_points(matrix, lever), atol=1.e-6)
            np.testing.assert_allclose(result.points_lidar[j], transform_points(matrix, points[j]), atol=1.e-6)
        with self.assertRaises(ValueError):
            align(dict(packet, ray_source="deskewed"), 0, ticks, movement(ticks), lever, history)
        with self.assertRaises(ValueError):
            align(dict(packet, frame_start=200000000), 0, ticks, movement(ticks), lever, history)

    def test_camera_offset_and_beam_origin_have_same_basis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"laser").mkdir()
            t = movement([450000000])[0]
            point = np.array([[1., 2., .4], [3., 2., -.1]])
            eyes = np.array([[.03, -.2, .09], [.02, -.22, .17]])
            write_beams(root/"laser/first.npz", t, point, eyes)
            result, origins = read_beams(root, "first")
            np.testing.assert_allclose(result, transform_points(t, point), atol=1.e-6)
            np.testing.assert_allclose(origins, transform_points(t, eyes), atol=1.e-6)


class MapPoseTests(unittest.TestCase):
    def test_corrections_are_left_multiplied_and_stop_at_last_map_frame(self):
        stamps = np.arange(10)*100000000
        original = movement(stamps)
        ids = np.array([1, 5, 7])
        adjustments = movement(stamps[ids])
        revised = adjustments @ original[ids]
        out = propagate(stamps, original, ids, revised)
        np.testing.assert_allclose(out[ids], revised, atol=1.e-10)
        np.testing.assert_allclose(out[3], movement(stamps[[3]])[0] @ original[3], atol=1.e-10)
        np.testing.assert_allclose(out[-1], adjustments[-1] @ original[-1], atol=1.e-10)

    def test_recording_may_continue_after_archive_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stamps = np.arange(10)*100000000
            np.savez(root/"track.npz", stamp_ns=stamps, poses=movement(stamps))
            np.testing.assert_allclose(measured_poses(root, "track", stamps[:3]), movement(stamps[:3]))
            with self.assertRaises(ValueError):
                measured_poses(root, "track", stamps[[0, 2, 3]])

    def test_static_dwell_and_sharp_motion_do_not_duplicate_indices(self):
        poses = np.tile(np.eye(4), (100, 1, 1))
        poses[50:, 1, 3] = 2.
        available = np.arange(100)[5::2]
        ids = distributed(poses, available, 36)
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertEqual(len(ids), 36)
        self.assertTrue(set(ids) <= set(available))
        with self.assertRaises(ValueError):
            distributed(poses, available, 49)

    def test_second_difference_regularization_preserves_constant_motion(self):
        linear = np.arange(36).reshape(12, 3).astype(float)
        np.testing.assert_allclose(reconcile(linear, np.zeros_like(linear), 2, 12.), linear, atol=1.e-8)
        noisy = linear.copy()
        noisy[5] += .7
        filtered = reconcile(noisy, np.zeros_like(linear), 2, 12.)
        self.assertLess(np.linalg.norm(filtered-linear), np.linalg.norm(noisy-linear))


    def test_exposure_corrects_history_and_interpolates_within_visit(self):
        times = np.arange(4, 11)*100000000
        original = movement(times)
        history = movement([200000000, 300000000])
        indices = np.array([0, 3, 6])
        left = movement([1400000000])[0]
        fixed, photo = exposures(times, original, indices, history, left @ original[indices], np.arange(len(times)))
        np.testing.assert_allclose(fixed, left @ original, atol=1.e-10)
        np.testing.assert_allclose(photo, left @ movement(times-15000000), atol=1.e-10)

    def test_old_motion_control_preserves_lidar_to_camera_offset(self):
        stamps = np.array([100000000, 200000000])
        path = sweep_path(movement(stamps), stamps, 1, stamps[0], stamps[1], 0)
        lever = np.array([.10, -.01, .12])
        packet = dict(xyz=np.array([[.1, .2, 1.]]), offset=np.array([0]),
                      raw_index=np.array([0]), origins=lever[None])
        corrected = align_packet("00001", packet, stamps[-1], (stamps[0], 1), path)
        camera = np.array([-lever[1], -lever[2], lever[0]])
        relative = np.linalg.inv(movement(stamps)[1]) @ movement(stamps)[0]
        expected = transform_points(relative, camera)
        np.testing.assert_allclose(corrected.ray_origins_lidar[0], [expected[2], -expected[0], -expected[1]])


class SharedSurfaceTests(unittest.TestCase):
    def test_recover_gauge_from_same_training_keys_only(self):
        with tempfile.TemporaryDirectory() as raw:
            parent, joined = Path(raw)/"parent", Path(raw)/"joined"
            a, b = dict(training="a", ticks=[0, 1, 2]), dict(training="b", ticks=[3])
            poses = np.repeat(np.eye(4)[None], 4, axis=0)
            poses[:, :3, 3] = [[0, 0, 0], [0, 1, 0], [1, 1, 0], [90, -50, 7]]
            change = movement([300000000])[0]
            keys = ("0_00000", "0_00001", "0_00002", "1_00003")
            for folder, segments, path in [(parent, [a], poses[:3]), (joined, [a, b], change@poses)]:
                folder.mkdir()
                (folder/"visits.json").write_text(json.dumps(dict(segments=segments)))
                (folder/"planes.json").write_text(json.dumps(dict(zip(keys, path.tolist()))))
            rotation, offset, fraction = surface_revisit.shared_frame(parent, joined)
            np.testing.assert_allclose(rotation, change[:3, :3].T, atol=1.e-12)
            np.testing.assert_allclose(offset, np.linalg.inv(change)[:3, 3], atol=1.e-12)
            self.assertEqual(fraction, .75)
            (joined/"planes.json").write_text((parent/"planes.json").read_text())
            with self.assertRaisesRegex(ValueError, "采样清单"):
                surface_revisit.shared_frame(parent, joined)
            (joined/"visits.json").write_text(json.dumps(dict(segments=[b, a])))
            with self.assertRaisesRegex(ValueError, "顺序"):
                surface_revisit.shared_frame(parent, joined)

    def mesh(self):
        """构造两个三角形共享一条边的单位方形。"""
        return surface_revisit.TriangleMesh(
            np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32),
            np.array([[0, 1, 2], [0, 2, 3]], np.int32), np.zeros((4, 3), np.uint8))

    def test_old_surface_support_needs_both_sides_and_same_orientation(self):
        current = self.mesh()
        previous = self.mesh()
        previous.faces[1] = [3, 2, 0]
        # 首点可用，其他点分别为两侧深度不一致、单侧缺失和反向面。
        with patch.object(surface_revisit, "FirstReturn") as query:
            query.return_value.trace.side_effect = [
                (np.array([.013, .013, 0, .013]), np.array([0, 0, -1, 1]), None),
                (np.array([.011, .007, .011, .011]), np.array([0, 0, 0, 1]), None),
            ]
            shift, eligible = surface_revisit.overlap_offsets(previous, current, .024, .75)
        np.testing.assert_array_equal(eligible, [True, False, False, False])
        np.testing.assert_allclose(shift[0], [0., 0., .001*.75*(1.-1./144.)**2])
        np.testing.assert_array_equal(shift[1:], 0.)

    def test_vertex_updates_reject_flips_and_float32_collapse(self):
        mesh = self.mesh()
        shift = np.zeros_like(mesh.vertices, dtype=float)
        shift[0] = [1.-1.e-10, 0., 0.]
        shift[3, 2] = .01
        changed = surface_revisit.preserve_orientation(mesh, shift)
        np.testing.assert_array_equal(changed.vertices[:3], mesh.vertices[:3])
        self.assertAlmostEqual(changed.vertices[3, 2], .01)
        np.testing.assert_array_equal(changed.faces, mesh.faces)
        self.assertEqual(mesh.vertices[3, 2], 0.)
        shift[0, 0] = 2.
        np.testing.assert_array_equal(surface_revisit.preserve_orientation(mesh, shift).vertices[:3],
                                      mesh.vertices[:3])

    def test_shared_volume_must_be_explicit_for_different_source_crops(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first, later = root/"first", root/"later"
            for n, folder in enumerate((first, later)):
                folder.mkdir()
                info = dict(keys=["00001"], region=[[0, 0, 0], [1, 2+n, 1]], anchor=np.eye(4).tolist(),
                            calibration=[512, 512, 292.57])
                (folder/"training.json").write_text(json.dumps(info))
                (folder/"camera.json").write_text(json.dumps({"00001": np.eye(4).tolist()}))
                for kind, ext in [("laser", ".npz"), ("rgb", ".png")]:
                    (folder/kind).mkdir()
                    (folder/kind/("00001"+ext)).touch()
                poses = movement([0, 100000000])
                np.savez(folder/"path.npz", ticks=[0, 100000000], camera=poses, history=poses[:1])
            with self.assertRaisesRegex(ValueError, "建模范围"):
                join_visits.join(first, later, root/"missing", "all")
            region = [0, 0, 0, 1, 4, 2]
            with patch.object(join_visits, "refine", return_value=np.stack([np.eye(4)]*2)):
                join_visits.join(first, later, root/"good", "all", region=region)
            result = json.loads((root/"good/training.json").read_text())
            self.assertEqual(result["region"], [region[:3], region[3:]])
            self.assertEqual(result["keys"], ["0_00001", "1_00001"])
            info["calibration"][-1] += 10
            (later/"training.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "相机模型"):
                join_visits.join(first, later, root/"bad", "all", region=region)


class ReturnVisitTests(unittest.TestCase):
    def test_multi_walk_entry_uses_disjoint_motion_and_one_joint_surface(self):
        project, frames = Path("experiment"), Path("survey")
        visits = [(Path(f"mission{i}"), Path(f"sensor{i}")) for i in range(4)]
        for count in (1, 2, 4):
            calls = []
            source = prepare_surveys(lambda *args: calls.append(args), project, visits[:count], frames,
                                     [0., 0., 0., 1., 2., 1.], 299, 90, "shared")
            self.assertEqual(source, frames/"fusion")
            for i in range(count):
                stream, align = calls[2*i:2*i+2]
                self.assertEqual(stream[0], project/"robot_stream.py")
                self.assertEqual(stream[1:3], visits[i])
                self.assertEqual(align[:3], (project/"render_clock.py", visits[i][1], stream[3]))
                self.assertEqual(align[3], stream[3]/"fusion")
            if count == 1:
                self.assertEqual([a[0].name for a in calls[2:]], ["map_refine.py", "camera_poses.py"])
            else:
                joint = calls[2*count:]
                self.assertEqual(len(joint), 1)
                sources = [frames/f"walk_{i}/fusion" for i in range(count)]
                self.assertEqual(joint[0][:6], (project/"join_visits.py", *sources[:2], source, "--budget", "shared"))
                self.assertEqual(joint[0][6:], ("--additional", *sources[2:]) if count > 2 else ())

    def test_three_traversals_share_the_original_budget_without_joining_odom(self):
        keys = tuple(range(299))
        parts = [select_keys(keys, i, 3, "shared") for i in range(3)]
        self.assertEqual(list(map(len, parts)), [100, 100, 99])
        self.assertEqual(sorted(x for segment in parts for x in segment), list(keys))
        self.assertEqual(select_keys(keys, 2, 3, "all"), keys)
        poses = movement(np.arange(299)*100000000)
        links = odometry_edges(poses, [0, 100, 200])
        self.assertEqual(len(links), 296)
        self.assertFalse({100, 200}.intersection(link["b"] for link in links))

    def test_joined_exposure_rejects_same_frame_numbers_from_another_recording(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"training.json").write_text("{}")
            (root/"camera.json").write_text("[]")
            segment = {"ticks": [15, 18], "training": sha256_file(root/"training.json"),
                       "poses": sha256_file(root/"camera.json")}
            (root/"visits.json").write_text(json.dumps({"segments": [segment, segment]}))
            poses = movement(np.arange(4)*100000000)
            path = root/"fitted.json"
            path.write_text(json.dumps(dict(zip(("0_00015", "0_00018", "1_00015", "1_00018"),
                                               poses.tolist()))))
            indices, selected = segment_poses(root, path, 1)
            np.testing.assert_array_equal(indices, [15, 18])
            np.testing.assert_array_equal(selected, poses[2:])
            with self.assertRaises(ValueError):
                segment_poses(root, path, -1)
            (root/"camera.json").write_text("[1]")
            with self.assertRaises(ValueError):
                segment_poses(root, path, 1)

    def test_views_outside_the_map_still_count_in_full_view(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            stream = path/"stream.npz"
            post = movement(np.arange(4)*100000000)
            post[:, 1, 3] = [0., 10.4, 9., 14.]
            np.savez(stream, post=post, test=[1, 2])
            labels = strata_by_position(stream, 10.4)
            self.assertEqual(labels, {"00001": "corridor", "00002": "hall"})
            (path/"withheld.json").write_text("{}")
            with patch.object(assessment, "HeldOut") as get, patch.object(assessment, "load") as load, \
                    patch.object(assessment, "FirstReturn") as cast:
                held = get.return_value
                held.poses = dict.fromkeys(labels, np.eye(4))
                held.laser_poses = {}
                held.view.side_effect = [(np.array([1., 2., 0.]), {"all": np.array(m)}) for m in
                                         [[False, False, False], [True, True, False]]]
                cast.return_value.cast.return_value = (np.array([1., 0., 0.]),)
                load.return_value.num_faces = 2
                result = assessment.geometry(path, stream, 2, strata=labels)
            self.assertEqual(result["groups"]["full"]["n"], 4)
            self.assertEqual(result["groups"]["all"]["n"], 2)
            self.assertEqual(result["groups"]["full_corridor"]["ok10"], .5)
            self.assertEqual(result["frames"]["00001"]["n"], 0)
            self.assertEqual(result["frames"]["00001"]["full"]["n"], 2)

    def test_two_runs_have_no_cross_run_odometry_edge(self):
        poses = movement([100000000, 200000000, 300000000, 100000000, 200000000])
        edges = odometry_edges(poses, [0, 3])
        self.assertEqual([(e["a"], e["b"]) for e in edges], [(0, 1), (1, 2), (3, 4)])
        for edge in edges:
            np.testing.assert_allclose(poses[edge["a"]] @ edge["T"], poses[edge["b"]], atol=1.e-10)

    def test_rigid_camera_transfer_preserves_original_world_rays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root/"visit"
            (src/"laser").mkdir(parents=True)
            (src/"rgb").mkdir()
            image, knot = movement([345000000, 360000000])
            target = np.array([[.3, .2, 1.4], [-.6, .7, 2.5]])
            origins = np.array([[.01, 0., .2], [.02, .01, .21]])
            info = dict(keys=["k"], calibration=[512, 512, 292.57],
                        region=[[-2.]*3, [3.]*3], anchor=knot.tolist())
            (src/"training.json").write_text(json.dumps(info))
            for name, pose in (("exposure", image), ("camera", knot)):
                (src/(name+".json")).write_text(json.dumps(dict(k=pose.tolist())))
            write_beams(src/"laser/k.npz", np.eye(4), target, origins)
            prepare(src, root/"query")
            end, eyes = read_beams(root/"query", "k")
            for observed, raw in ((end, target), (eyes, origins)):
                np.testing.assert_allclose(transform_points(image, observed),
                                           transform_points(knot, raw), atol=2.e-7)

    def test_independent_visit_metrics_use_first_world_and_do_not_export_training_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root/"a", root/"b"
            ta, tb, point = movement([500000000, 900000000, 1250000000])
            for i, (d, anchor) in enumerate(((a, ta), (b, tb))):
                data = d/"synchronized"
                data.mkdir(parents=True)
                np.savez(d/"truth.npz", anchor=anchor)
                (data/"training.json").write_text(json.dumps(dict(region=[i, i+5], keys=["one"])))
            for f in ("withheld.json", "beam_poses.json"):
                (data/f).write_text(json.dumps(dict(one=(tb @ point).tolist())))
            for name in ("laser", "rgb", "depth"):
                (data/name).mkdir()
            (data/"config.json").write_text("{}")
            out = root/"score"
            transfer(a, b, out)
            self.assertEqual(json.loads((out/"training.json").read_text()), dict(region=[0, 5], keys=[]))
            for f in ("withheld.json", "beam_poses.json"):
                measured = json.loads((out/f).read_text())
                np.testing.assert_allclose(measured["one"], ta @ point, atol=1.e-10)
