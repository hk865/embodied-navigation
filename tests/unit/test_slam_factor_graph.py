"""验证因子图的联合约束、窗口锚点与旧配置契约。"""

from dataclasses import asdict, replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.accel import get_accel_status
from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.factor_graph import (
    FactorGraph, GravityPrior, OrientedPlaneCluster, ProprioPreint, RelativeSE3,
)
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.planar_ba import (
    refine_poses_oriented_planar_ba, refine_window_oriented_planar_ba,
)
from embodied_navigation.localization_mapping.proprio_observer.contract import ProprioMotionPrior


def prior(transform, stamp):
    return ProprioMotionPrior(transform, np.zeros(3), np.ones(3), np.ones(6) * 0.1,
                             0.0, "stance", True, stamp)


def constrained_graph():
    graph = FactorGraph()
    graph.add_node("start", np.eye(4))
    graph.add_node("middle", np.eye(4))
    raised = np.eye(4)
    raised[2, 3] = 1.0
    graph.add_node("end", raised)
    graph.add_factor(RelativeSE3("start", "middle", np.eye(4), np.eye(6)))
    graph.add_factor(ProprioPreint("middle", "end", prior(np.eye(4), 2)))
    graph.add_factor(GravityPrior("end", np.array([0.0, 0.0, 1.0]), 0.1))
    points = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    graph.add_factor(OrientedPlaneCluster("end", points, np.zeros(3), np.array([0, 0, 1.0]), 0.01))
    return graph


class FactorGraphTests(unittest.TestCase):
    def test_mixed_factors_reduce_cost_and_preserve_anchor(self):
        graph = constrained_graph()
        result = graph.optimize()
        self.assertLess(result["error_after"], 1e-6)
        self.assertLess(result["error_after"], result["error_before"])
        np.testing.assert_allclose(graph.pose("end"), np.eye(4), atol=1e-5)
        np.testing.assert_array_equal(graph.pose("start"), np.eye(4))

    def test_fixed_plane_used_by_global_and_window_solvers(self):
        for window in (False, True):
            with self.subTest(window=window):
                graph = constrained_graph()
                empty = [np.empty((0, 3)) for _ in graph.poses]
                if window:
                    updates, result = refine_window_oriented_planar_ba(graph, empty, 2)
                    if result.used_cpp:
                        self.assertEqual(set(updates), {2})
                        pose = updates[2]
                    else:
                        self.assertEqual(updates, {})
                else:
                    result = refine_poses_oriented_planar_ba(graph, empty)
                    pose = result.poses[2]
                available, _ = get_accel_status()
                self.assertEqual(result.used_cpp, available)
                if available:
                    self.assertEqual(result.clusters_used, 1)
                    self.assertEqual(result.obs_used, 4)
                    self.assertGreater(result.accepted_steps, 0)
                    self.assertLess(result.error_after, result.error_before)
                    np.testing.assert_allclose(pose, np.eye(4), atol=1e-4)
                else:
                    self.assertEqual(result.accepted_steps, 0)
                    self.assertEqual(graph.pose("end")[2, 3], 1.0)

    def test_ingest_requires_temporally_matched_proprio_window(self):
        backend = SlamBackend(BackendConfig())
        points = np.eye(3)
        first = Keyframe((0, 0), 0, np.eye(4), np.eye(4), points)
        second = Keyframe((0, 1), 1, np.eye(4), np.eye(4), points)
        self.assertNotIn("error", backend.ingest(first))
        bad = ProprioPreint(first.key, second.key, prior(np.eye(4), 2))
        self.assertIn("error", backend.ingest(second, proprio_preint=bad))
        self.assertEqual(backend.graph.keys, [first.key])
        valid = ProprioPreint(first.key, second.key, prior(np.eye(4), 1))
        self.assertNotIn("error", backend.ingest(second, proprio_preint=valid))
        self.assertEqual(len(backend.graph.edges), 2)
        np.testing.assert_allclose(backend.graph.edges[-1][3], np.eye(6) * 10)

    def test_flat_config_and_owned_group_are_mutually_visible(self):
        config = BackendConfig.from_dict({"planar_ba_voxel_m": 0.38, "zupt_enabled": True})
        self.assertEqual(config.planar.voxel_m, 0.38)
        self.assertTrue(config.stationary.enabled)
        config.planar.voxel_m = 0.47
        config.zupt_enabled = False
        self.assertEqual(config.planar_ba_voxel_m, 0.47)
        self.assertFalse(config.stationary.enabled)
        copied = replace(config, planar_ba_voxel_m=0.55)
        self.assertEqual(copied.planar.voxel_m, 0.55)
        self.assertEqual(config.planar.voxel_m, 0.47)
        self.assertEqual(config, BackendConfig.from_dict(asdict(config)))
        self.assertNotIn("planar", asdict(config))

    def test_old_flat_config_snapshot_restores_owned_groups(self):
        old_fields = asdict(BackendConfig())
        old_fields.update(planar_ba_voxel_m=0.41, zupt_enabled=True)
        restored = BackendConfig.__new__(BackendConfig)
        original = BackendConfig.from_dict(old_fields)
        restored.__setstate__({key: getattr(original, key) for key in old_fields})
        self.assertEqual(original, restored)
        self.assertEqual(restored.planar.voxel_m, 0.41)
        self.assertTrue(restored.stationary.enabled)
