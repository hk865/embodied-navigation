"""核验未对齐位姿、协方差坐标和独立样本置信区间。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from embodied_navigation.localization_mapping.backend.consistency_metrics import (
    normalized_anees, score_covariance_stream, trajectory_anees,
)
from embodied_navigation.localization_mapping.backend.evaluation import replay_backend, save_evaluation_bundle
from embodied_navigation.localization_mapping.backend.odometry_output import corrected_odometry
from embodied_navigation.localization_mapping.backend.pose_health import PoseHealth


class SlamConsistencyTest(unittest.TestCase):
    def test_calibrated_pose_and_position(self):
        rng = np.random.default_rng(454)
        for d in (3, 6):
            a = rng.normal(size=(d, d))
            cov = a @ a.T + np.eye(d)
            n = 1000
            errors = rng.normal(size=(n, d)) @ np.linalg.cholesky(cov).T
            result = normalized_anees(errors, np.broadcast_to(cov, (n, d, d)), trial_ids=range(n))
            low, high = result["independent_95_interval"]
            self.assertLess(low, result["normalized_anees"])
            self.assertLess(result["normalized_anees"], high)
            np.testing.assert_allclose([low, high], chi2.ppf([0.025, 0.975], d*n) / (d*n))
            with self.assertRaises(ValueError):
                normalized_anees(errors, np.broadcast_to(cov, (n, d, d)), trial_ids=[0] * n)

    def test_lever_arm_and_reference_rotation(self):
        p = np.tile(np.eye(4), (2, 1, 1))
        mount = np.eye(4)
        mount[:3, 3] = [1, 0, 0]
        reference = np.eye(4)
        reference[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        truth = reference @ p @ mount
        truth[:, 0, 3] += 2
        cov = np.tile(np.eye(6), (2, 1, 1))
        cov[1] = np.nan
        result = trajectory_anees(p, truth, cov, [True, False], T_reference_world=reference,
                                  T_sensor_body=mount, position_only=True)
        self.assertEqual(result["samples"], 1)
        self.assertAlmostEqual(result["normalized_anees"], 2 / 3)
        self.assertIsNone(result["independent_95_interval"])
        empty = trajectory_anees(p, truth, cov, [False, False],
                                 T_reference_world=reference, T_sensor_body=mount)
        self.assertIsNone(empty["normalized_anees"])

    def test_adopted_pose_is_the_recorded_posterior(self):
        raw = np.eye(4)
        posterior = raw.copy()
        posterior[1, 3] = 0.8
        cov = np.diag(np.arange(1., 7.))
        health = PoseHealth(50, 55, 75, 2, 0, "map", posterior,
                            covariance_valid=True, covariance_6x6=tuple(cov.ravel()))
        kf = SimpleNamespace(key=(2, 1), stamp_ns=50, T_odom_body=raw)
        graph = SimpleNamespace(keys=[kf.key], poses=[posterior], index={kf.key: 0}, pose=lambda _: posterior)
        backend = SimpleNamespace(frame_id="map", graph=graph, T_world_odom=None,
                                  ingest=lambda _: {"pose_health": health.as_dict()})
        replay = replay_backend(backend, [kf])
        np.testing.assert_array_equal(replay.frontend_poses[0], raw)
        np.testing.assert_array_equal(replay.online_adopted_poses[0], posterior)
        np.testing.assert_array_equal(replay.online_covariance_6x6[0], cov)
        backend.frame_id = "other"
        replay = replay_backend(backend, [kf])
        self.assertFalse(replay.online_covariance_valid[0])

    def test_ros_pose_covariance_follows_frame_and_posterior(self):
        pose = np.eye(4)
        correction = np.eye(4)
        rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        correction[:3, :3] = rotation
        covariance = np.diag(np.arange(1., 7.))
        covariance[0, 3] = covariance[3, 0] = 0.2
        health = PoseHealth(10, 10, None, 0, 1, "map", correction,
                            covariance_valid=True, covariance_6x6=tuple(covariance.ravel()))
        _, ros = corrected_odometry(pose, covariance, correction, stamp_ns=9, frame_id="map", health=health)
        basis = np.kron(np.eye(2), rotation)
        np.testing.assert_allclose(ros, basis @ covariance @ basis.T)
        new_pose, ros = corrected_odometry(pose, None, None, stamp_ns=10, frame_id="map", health=health)
        np.testing.assert_array_equal(new_pose, correction)
        expected = np.block([[covariance[3:, 3:], covariance[3:, :3] @ rotation.T],
                             [rotation @ covariance[:3, 3:], rotation @ covariance[:3, :3] @ rotation.T]])
        np.testing.assert_allclose(ros, expected)

    def test_raw_tum_and_stage_bound_marginals(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        aligned = poses.copy()
        aligned[:, 0, 3] = 77
        stamps = np.array([0.0, 1.0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save_evaluation_bundle(path, {}, {"truth_poses": poses, "stamps_s": stamps,
                                   "final_raw_poses": poses, "final_aligned_init_poses": aligned})
            self.assertEqual(np.loadtxt(path / "tum/final_raw.tum")[0, 1], 0)
            self.assertEqual(np.loadtxt(path / "tum/final.tum")[0, 1], 77)
            archive = path / "marginals.npz"
            np.savez(archive, trajectory_type="causal_online", tangent_order="rot_B_trans_W",
                     stamps_s=stamps, covariance_6x6=np.tile(np.eye(6), (2, 1, 1)),
                     covariance_valid=[True, True], T_reference_world=np.eye(4))
            with self.assertRaises(ValueError):
                score_covariance_stream(archive, "global_final", stamps, poses, poses, T_sensor_body=np.eye(4))
            with self.assertRaises(ValueError):
                score_covariance_stream(archive, "causal_online", stamps + 0.1, poses, poses, T_sensor_body=np.eye(4))
            actual = score_covariance_stream(archive, "causal_online", stamps, poses, poses, T_sensor_body=np.eye(4))
            self.assertEqual(actual["normalized_anees"], 0)
