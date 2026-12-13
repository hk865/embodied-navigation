"""验证固定/自由面互斥以及粗解与联合平差的原子提交。"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.localization_mapping.backend import planar_ba
from embodied_navigation.localization_mapping.backend.backend import SlamBackend
from embodied_navigation.localization_mapping.backend.config import BackendConfig
from embodied_navigation.localization_mapping.backend.factor_graph import FactorGraph, OrientedPlaneCluster, ProprioPreint
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import BeamEvidence, MapCoreBridge, build_frame_batch
from embodied_navigation.localization_mapping.backend.optimizer import OptimizationScheduler
from embodied_navigation.localization_mapping.backend.planar_ba import PlanarBaResult
from embodied_navigation.localization_mapping.backend.session import MappingSession
from embodied_navigation.localization_mapping.backend.surfaces import SurfaceConfig
from embodied_navigation.localization_mapping.proprio_observer.contract import ProprioMotionPrior


class OptimizerOwnershipTests(unittest.TestCase):
    def test_legacy_proprio_factor_respects_sensor_time_and_conditional_contact_ownership(self):
        first = Keyframe((0, 1), 100, np.eye(4), np.eye(4), np.eye(3))
        second = replace(first, key=(0, 2), stamp_ns=200)
        prior = ProprioMotionPrior(np.eye(4), np.zeros(3), np.ones(3), np.ones(6), 0., "stance", True, 200,
                                  observation_ids=("unused-leg-id",))
        factor = ProprioPreint(first.key, second.key, prior)
        for consumed, expected in ((("imu", 150, 250), 1), (("contact:imu", 100, 200), 1),
                                   (("imu", 0, 100), 2), (("other", 100, 200), 2)):
            with self.subTest(consumed=consumed):
                backend = SlamBackend(BackendConfig())
                backend.ingest(first)
                event = backend.ingest(second, proprio_preint=factor, consumed_imu_windows=(consumed,))
                self.assertNotIn("error", event)
                self.assertEqual(len(backend.graph.edges), expected)
                self.assertEqual("unused-leg-id" in backend.used_observations, expected == 2)
                self.assertEqual(("imu", 100, 200) in backend.used_windows, expected == 2)

    def test_pose_conflict_rolls_back_local_state_and_keeps_raw_receipt(self):
        identity = SimpleNamespace(map_id="hall", session_id="run", epoch=0, as_of_ns=0, pose_revision=0)
        core = Mock()
        core.latest.return_value = SimpleNamespace(key=identity, anchors={}, frame_id="map",
                                                  coverage=SimpleNamespace(missing_reasons=()))
        core.submit_frame.return_value = SimpleNamespace(batch_id="raw", end_offset=5, pose_revision=0, status="committed")
        core.publish_poses.side_effect = [SimpleNamespace(pose_revision=1), ValueError("stale base pose revision"),
                                          SimpleNamespace(pose_revision=3)]
        config = BackendConfig(dynamic_filter_enabled=True)
        backend = SlamBackend(config, map_bridge=MapCoreBridge(core, core))
        points = np.array([(3., .05*y, .05*z) for y in range(5) for z in range(5)])
        first = Keyframe((0, 1), 100, np.eye(4), np.eye(4), points)
        self.assertNotIn("error", backend.ingest(first))
        previous = backend.previous_frame
        before_health = backend.pose_health
        before_counters = backend.counters.copy()
        second = replace(first, key=(0, 2), stamp_ns=200, selected_observation_ids=("from-lio",))
        rejected = backend.ingest(second, consumed_pixel_ids=("pixel",), consumed_imu_windows=(("imu", 2, 3),))
        self.assertEqual(rejected["skipped_reason"], "stale_pose_revision")
        self.assertEqual(rejected["coverage_receipt"]["rays"], len(points))
        self.assertIsNone(backend.pending_publication)
        self.assertIs(backend.previous_frame, previous)
        self.assertIs(backend.pose_health, before_health)
        self.assertEqual(backend.counters, before_counters)
        self.assertEqual(backend.graph.keys, [first.key])
        self.assertEqual(list(backend.map.keyframes), [first.key])
        self.assertEqual(backend.index.keys, [first.key])
        self.assertEqual(backend.dynamic_filter.scan_count, 1)
        self.assertFalse(backend.used_observations or backend.used_pixels or backend.used_windows)
        self.assertEqual(backend.graph_version, 1)
        self.assertFalse(backend.optimizer.pending_poses)
        third = replace(first, key=(0, 3), stamp_ns=300)
        self.assertEqual(backend.ingest(third)["pose_revision"], 3)
        self.assertEqual(backend.graph.keys, [first.key, third.key])
        self.assertEqual(core.submit_frame.call_count, 3)

    def test_face_orientation_uses_observer_in_historical_anchor(self):
        points = np.array([(x*.06, y*.06, 2.) for x in range(1, 5) for y in range(1, 5)])
        key = SimpleNamespace(map_id="hall", session_id="run", epoch=0)
        capture_pose = np.eye(4)
        capture_pose[2, 3] = 3.
        cfg = SurfaceConfig(cell_m=2., min_points=8)
        for origins in (np.broadcast_to([0., 0., 3.], points.shape), None):
            with self.subTest(has_origins=origins is not None):
                beams = BeamEvidence(points, origins, None, np.zeros(len(points)), np.arange(len(points)), .03)
                batch = build_frame_batch(key, "scan", "historic", 10, 20, "calib", beams, np.eye(4), cfg,
                                          T_anchor_capture=capture_pose if origins is None else np.eye(4))
                patch, = batch.local_support
                self.assertGreater(patch["contribution"]["normal_K"][2], .99)

    def test_direct_global_and_lazy_window_exclude_fixed_measurement_frames(self):
        graph = FactorGraph()
        pts = np.array([[1., 2., 3.], [2., 2., 3.], [1., 3., 3.]])
        for i in range(4):
            graph.add_node(i, np.eye(4))
        graph.add_factor(OrientedPlaneCluster(2, pts, pts[0], np.array([0., 0., 1.]), .05))
        calls = []

        def capture(poses, points, *_args, **kwargs):
            calls.append((points, kwargs["plane_clusters"]))
            return None

        with patch.object(planar_ba, "cpp_run_oriented_planar_ba", side_effect=capture):
            planar_ba.refine_poses_oriented_planar_ba(graph, [pts]*4)
            source = Mock(return_value=pts)
            planar_ba.refine_window_oriented_planar_ba(graph, source, 3)
        self.assertNotIn(2, [call.args[0] for call in source.call_args_list])
        for points, fixed in calls:
            self.assertEqual(len(points[2]), 0)
            self.assertEqual(len(points[3]), len(pts))
            self.assertEqual(len(fixed), 1)
            np.testing.assert_array_equal(fixed[0][1], pts)

    @staticmethod
    def _scheduler(solver):
        config = BackendConfig.from_dict({"planar_ba_enabled": True, "planar_ba_global_every": 2})
        state = MappingSession(config, map_bridge=object())
        for i in range(4):
            pose = np.eye(4)
            pose[0, 3] = i * 2.
            state.graph.add_node(i, pose)
            state.map.add(Keyframe(i, i+1, pose, np.eye(4), np.zeros((2, 3))), pose, np.zeros((2, 2)))
            if i:
                state.graph.add_edge(i-1, i, np.eye(4), np.eye(6))
        return OptimizationScheduler(state, global_solver=solver)

    def test_invalid_or_nondecreasing_joint_solve_rolls_back_coarse_seed(self):
        for failure in ("raise", "objective", "invalid_pose", "moved_anchor", "shape"):
            with self.subTest(failure=failure):
                calls = []

                def solver(graph, *_args, **_kwargs):
                    calls.append(float(graph.poses[-1][0, 3]))
                    if failure == "raise":
                        graph.poses[0][1, 1] = np.nan
                        raise RuntimeError("failed trial")
                    poses = [p.copy() for p in graph.poses]
                    if failure == "invalid_pose":
                        poses[2][1, 1] = 0.
                    if failure == "moved_anchor":
                        poses[0][0, 3] = 1.
                    if failure == "shape":
                        poses.pop()
                    return PlanarBaResult(poses, True, 1, 6, 2, 5., 6. if failure == "objective" else 4., .1, True)

                scheduler = self._scheduler(solver)
                state = scheduler.state
                original = np.array(state.graph.poses)
                with patch("embodied_navigation.localization_mapping.backend.optimizer.accel"):
                    if failure == "raise":
                        with self.assertRaisesRegex(RuntimeError, "failed trial"):
                            scheduler.after_keyframe(0, None)
                    else:
                        self.assertFalse(scheduler.after_keyframe(0, None))
                self.assertEqual(len(calls), 1)
                self.assertLess(calls[0], .05)
                self.assertFalse(scheduler.pending_poses)
                np.testing.assert_array_equal(original, state.graph.poses)
                np.testing.assert_array_equal(original, list(state.map.poses.values()))
                self.assertEqual(state.graph_version, 0)

    def test_coarse_descent_with_no_plane_support_can_commit_once(self):
        def no_planes(graph, *_args, **_kwargs):
            return PlanarBaResult(graph.poses, True, 0, 0, 0, 0., 0., .1, True)

        scheduler = self._scheduler(no_planes)
        graph = scheduler.state.graph
        orig_cost = graph._cost(graph.poses)
        with patch("embodied_navigation.localization_mapping.backend.optimizer.accel"):
            self.assertTrue(scheduler.after_keyframe(0, None))
        self.assertLess(graph._cost(graph.poses), orig_cost)
        self.assertEqual(scheduler.state.graph_version, 1)
        np.testing.assert_array_equal(graph.poses, list(scheduler.state.map.poses.values()))
        self.assertEqual(set(scheduler.pending_poses), set(graph.keys))
