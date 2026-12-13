"""检验检查点雅可比、双时钟预测、半衰期、未知和即时制动。"""

import unittest
from types import SimpleNamespace

import numpy as np

from embodied_navigation.planning.dynamic_clearance import (
    DynamicClearance, braking_distance, decayed_cost, directional_margin, relative_point_covariance,
)
from embodied_navigation.common.geometry import pose_from_xyz_yaw


class DynamicClearanceTests(unittest.TestCase):
    def track(self, **fields):
        values = dict(instance_id="walker", anchor_id="door", state="candidate", measured_ns=0,
                      available_ns=5, valid_until_ns=2_000_000_000,
                      local_box=((-.05, -.05, .1), (.05, .05, .4)),
                      velocity_W=(0., 0., 0.), covariance=None, forecast=(), clear_evidence_ids=())
        return SimpleNamespace(**dict(values, **fields))

    def sweep(self, track, *, anchor=None, as_of=5, times=(5, 10), stop=0.):
        scene = DynamicClearance((track,), {"door": np.eye(4) if anchor is None else anchor}, as_of)
        return scene.sweep((0., 0., 0.), (1., 0., 0.), *times, radius_m=.1, height_m=.5,
                           stop_distance_m=stop)

    def test_measured_anchor_candidate_brakes_before_endpoint(self):
        pose = pose_from_xyz_yaw((1.3, 0., 0.), np.pi/2)
        track = self.track()
        self.assertEqual(self.sweep(track, anchor=pose).status, "reachable")
        stop = braking_distance(.6, .1, .9)
        self.assertAlmostEqual(stop, .26)
        hit = self.sweep(track, anchor=pose, stop=stop)
        self.assertEqual((hit.status, hit.dependencies), ("blocked", ("walker",)))
        self.assertEqual(self.sweep(self.track(state="evicted"), anchor=pose, stop=stop).status, "reachable")
        self.assertEqual(self.sweep(track, anchor=pose, stop=stop, as_of=4).status, "reachable")

    def test_swept_forecast_between_samples_and_expired_occlusion(self):
        pose = pose_from_xyz_yaw((.5, -1., 0.))
        track = self.track(forecast=((1_000_000_000, (.45, .95, .1), (.55, 1.05, .4)),))
        hit = self.sweep(track, anchor=pose, times=(5, 1_000_000_000))
        self.assertEqual(hit.status, "blocked")
        late = (3_000_000_000, 3_500_000_000)
        self.assertEqual(self.sweep(self.track(), times=late).status, "unknown")
        self.assertEqual(self.sweep(self.track(clear_evidence_ids=("empty",)), times=late).status, "reachable")
        self.assertEqual(self.sweep(self.track(), times=(5, 5)).status, "blocked")
        moving = self.track(velocity_W=(1., 0., 0.))
        self.assertEqual(self.sweep(moving, times=late).status, "unknown")
        self.assertEqual(self.sweep(self.track(), anchor=pose_from_xyz_yaw((.5, 0., 0.)),
                                    times=(5, 5)).status, "blocked")
        self.assertAlmostEqual(decayed_cost(1., 2_000_000_000, 1.), .25)

    def test_each_track_retains_its_cost_and_half_life(self):
        a = self.track(instance_id="a")
        b = self.track(instance_id="b")
        far = pose_from_xyz_yaw((0., .55, 0.))
        scene = DynamicClearance((a, b), {"door": far}, 5, track_costs=(("a", 2., 1.), ("b", 4., .5)))
        result = scene.sweep((0., 0., 0.), (0., 0., 0.), 1_000_000_000, 1_000_000_000,
                             radius_m=0., height_m=.5)
        self.assertEqual(result.dependencies, ("a", "b"))
        self.assertAlmostEqual(result.risk_cost, 1.)

    def test_direction_and_shared_reference_jacobian(self):
        health = SimpleNamespace(T_world_body=pose_from_xyz_yaw((4., 8., 0.), np.pi/2),
                                 reference_point_B=(.25, 0., 0.), tangent_order="trans_B_rot_B",
                                 perturbation_side="right", covariance_valid=True,
                                 covariance_6x6=np.diag([.04, .0001, 0., 0., 0., .01]).ravel())
        cov = relative_point_covariance(health, (1.25, 0., 0.))
        np.testing.assert_allclose(cov, np.diag([.0101, .04, 0.]), atol=1e-12)
        self.assertAlmostEqual(directional_margin(cov, (0., 2., 0.)), .6)
        health.tangent_order = "rot_B_trans_W"
        health.covariance_6x6 = np.diag([0., 0., .01, .04, .0001, 0.]).ravel()
        cov = relative_point_covariance(health, (1.25, 0., 0.), obstacle_cov_W=np.diag([.01, 0., 0.]),
                                        cross_cov_W=np.diag([.005, 0., 0.]))
        self.assertAlmostEqual(directional_margin(cov, (1., 0., 0.)), 3*np.sqrt(.05))
