"""Waypoint, staircase and shared-state boundary tests with deterministic NavMesh doubles."""

from __future__ import annotations

from types import SimpleNamespace
import sys
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import empty_radius_flags
from embodied_navigation.agent.adapters.habitat_runner.stepping import EpisodeStepper
from embodied_navigation.agent.adapters.habitat_scene_pool import (
    ReferenceStateRestoreError,
    SharedHabitatSceneHost,
)
from embodied_navigation.planning.exploration.habitat_memory_runner import hab_to_mem


class TestEpisodeStepper(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(position=np.zeros(3), rotation=np.array([1, 0, 0, 0]))
        agent = mock.Mock()
        agent.get_state.return_value = self.state
        self.sim = mock.Mock(agents=[agent])
        self.sim.pathfinder.snap_point.side_effect = lambda xyz: xyz
        self.sim.pathfinder.is_navigable.return_value = True

        def find_path(query):
            query.geodesic_distance = float(np.linalg.norm(query.requested_start - query.requested_end))
            return True

        self.sim.pathfinder.find_path.side_effect = find_path
        daemon = mock.Mock()
        daemon.agent_pose.side_effect = lambda: (
            hab_to_mem(self.state.position), 0.0, self.state.position.copy(),
        )
        state = dict(max_prim_budget=1, primitives_used=0, traveled_m=0.0,
                     min_gt_geo_m=float("inf"), min_gt_euc_m=float("inf"),
                     reached_by_radius=empty_radius_flags(), gt_list=[], stop_radius_m=1.0)
        self.stepper = EpisodeStepper(
            sim=self.sim, daemon=daemon, seed=1, approach_profile="standard", active_state=state,
            on_sim_fn=lambda sim, fn: fn(sim),
            eval_gt_proximity_fn=lambda *args: (2.0, 2.0, False, None, empty_radius_flags()),
        )
        self.hab = mock.Mock()
        self.hab.ShortestPath = SimpleNamespace
        patch = mock.patch.dict(sys.modules, {"habitat_sim": self.hab})
        patch.start()
        self.addCleanup(patch.stop)

    def test_budget_exhaustion_precedes_motion_and_snap(self):
        self.stepper.active_state["primitives_used"] = 1
        for result in (self.stepper.step_prims("move_forward", 2),
                       self.stepper.step_goal([0, 0, 0]), self.stepper.step_stairs("up")):
            self.assertEqual((result["status"], result["reason"], result["primitives"]),
                             ("failed", "primitive_budget_exhausted", 0))
        self.sim.pathfinder.snap_point.assert_not_called()
        self.sim.step.assert_not_called()

    def test_snap_displacements_connectivity_and_residual_floor_gate(self):
        for bad in ([0.6, 0, 0], [0, 2.4, 0]):
            self.sim.pathfinder.snap_point.side_effect = lambda xyz: np.array(bad)
            self.assertEqual(self.stepper.step_goal([0, 0, 0])["status"], "blocked")
        self.sim.pathfinder.snap_point.side_effect = lambda xyz: xyz
        self.sim.pathfinder.find_path.side_effect = None
        self.sim.pathfinder.find_path.return_value = False
        self.assertEqual(self.stepper.step_goal([0, 0, 0])["status"], "blocked")
        self.hab.GreedyGeodesicFollower.assert_not_called()

        self.sim.pathfinder.find_path.side_effect = lambda query: setattr(query, "geodesic_distance", 1.7) or True
        self.hab.GreedyGeodesicFollower.return_value.next_action_along.return_value = "stop"
        result = self.stepper.step_goal([0, 0, 1.7])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["remaining_geodesic_m"], 1.7)

    def test_stair_motion_against_requested_direction(self):
        self.sim.pathfinder.get_random_navigable_point.return_value = np.array([0, 1.8, 0])
        self.hab.GreedyGeodesicFollower.return_value.next_action_along.return_value = "move_forward"
        self.sim.step.side_effect = lambda act: setattr(self.state, "position", np.array([0, -1.3, 0]))
        result = self.stepper.step_stairs("up")
        self.assertEqual(result["dz_m"], -1.3)
        self.assertEqual(result["reason"], "opposite_stair_direction")
        self.assertEqual(result["status"], "blocked")

    def test_failed_reference_restoration_quarantines_shared_scene(self):
        def broken(sim):
            raise ReferenceStateRestoreError("camera_restore_failed")

        with SharedHabitatSceneHost(sim_factory=lambda: self.sim, precompute_gt=False) as host:
            a = host.create_session("a")
            b = host.create_session("b")
            with self.assertRaises(ReferenceStateRestoreError):
                a.run_atomic(broken)
            with self.assertRaisesRegex(RuntimeError, "scene_quarantined"):
                b.get_sensor_observations()
            a.drop()
            b.drop()

    def test_approach_profile_follower_goal_radius_and_straight_thresh(self):
        """验证不同 approach_profile 对 GreedyGeodesicFollower goal_radius 与到达阈值的影响，及阻塞不误判到达。"""
        for profile, expected_r in (("standard", 0.45), ("strict_viewpoint", 0.12), ("stretch_viewpoint", 0.08)):
            self.hab.GreedyGeodesicFollower.reset_mock()
            self.hab.GreedyGeodesicFollower.return_value.next_action_along.side_effect = None
            self.hab.GreedyGeodesicFollower.return_value.next_action_along.return_value = "stop"
            self.sim.pathfinder.find_path.side_effect = None
            self.sim.pathfinder.find_path.return_value = True
            self.stepper.approach_profile = profile
            # 重置 find_path 使残余测地距离返回 0.15 m
            self.sim.pathfinder.find_path.side_effect = lambda q: setattr(q, "geodesic_distance", 0.15) or True
            res = self.stepper.step_goal([0, 0, 0])
            self.assertEqual(res["status"], "completed")
            _, kwargs = self.hab.GreedyGeodesicFollower.call_args
            self.assertAlmostEqual(kwargs["goal_radius"], expected_r, delta=1e-6)

        # 当 follower 抛出 GreedyFollowerError 且零步移动时，即使残距 <= 0.18 m 也不应误报 waypoint_reached
        class _DummyFollowerErr(Exception):
            pass

        self.hab.errors = SimpleNamespace(GreedyFollowerError=_DummyFollowerErr)
        self.hab.GreedyGeodesicFollower.return_value.next_action_along.side_effect = _DummyFollowerErr("blocked")
        self.stepper.approach_profile = "stretch_viewpoint"
        blocked_res = self.stepper.step_goal([0, 0, 0])
        self.assertEqual(blocked_res["status"], "blocked")
        self.assertEqual(blocked_res["reason"], "follower_blocked")
