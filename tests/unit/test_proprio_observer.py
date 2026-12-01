"""验证本体感知契约、因果分片、策略等价性及动态点云接口。"""

from dataclasses import replace
from importlib.util import find_spec
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.b6_bridge import (
    adapt_imm_or_lidar_prior, mahalanobis_gate_weight, prior_to_se3_step,
)
from embodied_navigation.localization_mapping.proprio_observer.contract import (
    CHANNELS, PolicyMixSpec, ProprioHistoryWindow, ProprioMotionPrior, TerrainMixSpec,
)
from embodied_navigation.localization_mapping.proprio_observer.dataset import (
    MotionWindowDataset, split_episodes, write_episode,
)
from tests.unit.proprio_model_checks import exercise_loss_descent
from tests.unit.proprio_policy_checks import FrozenPolicyChecks


class ProprioObserverChecks(unittest.TestCase):
    def test_sensor_window_and_mixture(self):
        data = {key: np.zeros((4, width)) for key, width in CHANNELS.items()}
        window = ProprioHistoryWindow(np.arange(4), **data)
        for change in ({"timestamp_ns": np.array([0, 1, 0, 3], dtype="uint64")},
                       {"imu_accel": np.zeros((4, 2))}, {"policy_latent": np.zeros((3, 8))},
                       {"foot_contact": np.full((4, 4), np.nan)}):
            with self.assertRaises(ValueError):
                replace(window, **change)
        self.assertEqual(dict(TerrainMixSpec({"flat": 3, "stairs": 1}).weights),
                         {"flat": 0.75, "stairs": 0.25})
        for weights in ({"unknown": 1}, {"zupt": -1}, {"zupt": 0}, {"zupt": np.nan}):
            with self.assertRaises(ValueError):
                PolicyMixSpec(weights)

    def test_prior_rotation_covariance_and_b6(self):
        pred = {"delta_body": np.array([1, 0, 0, 0, 0, np.pi / 2]), "vel_body": np.ones(3),
                "slip_logits": 0.0, "logvar_vel": np.zeros(3), "logvar_delta": np.zeros(6)}
        prior = ProprioMotionPrior.from_prediction(pred, 1000000000, "walk")
        self.assertEqual(prior.slip_prob, 0.5)
        start = prior.delta_t_body
        out = adapt_imm_or_lidar_prior(prior, start, 0, np.ones(6), np.ones(6))
        np.testing.assert_allclose(out.robot_pose_world[:3, 3], [1, 1, 0], atol=1e-7)
        np.testing.assert_allclose(out.trajectory.pose_at(0.5)[:3, 3], [1, 0.5, 0], atol=1e-7)
        self.assertAlmostEqual(out.weight, np.exp(-1.5))
        with self.assertRaises(ValueError):
            prior_to_se3_step(replace(prior, valid=False), start)
        for updates in ({"slip_prob": 1.1}, {"cov_vel_diag": [1, 0, 1]},
                        {"delta_t_body": np.zeros((4, 4))}):
            with self.assertRaises(ValueError):
                replace(prior, **updates)
        with self.assertRaises(ValueError):
            mahalanobis_gate_weight([0], [0])

    def test_episode_split_and_window_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = 10
            data = {key: np.zeros((frames, width)) for key, width in CHANNELS.items()}
            data["imu_accel"][:, 0] = np.arange(frames)
            poses = np.column_stack([np.zeros(frames), np.arange(frames), np.zeros(frames)])
            yaw = np.full(frames, np.pi / 2)
            quat = np.column_stack([np.cos(yaw / 2), np.zeros((frames, 2)), np.sin(yaw / 2)])
            args = dict(data, timestamp_ns=np.arange(frames), quat_wxyz=quat, pos_world=poses,
                        slip=np.zeros(frames), zupt=np.zeros(frames), vel_body=np.ones((frames, 3)),
                        policy_latent=np.arange(frames)[:, None])
            for i in range(8):
                write_episode(directory, str(i), "stairs" if i % 2 else "flat", "zupt", **args)
            with self.assertRaises(FileExistsError):
                write_episode(directory, "0", "flat", "zupt", **args)
            train, val = [MotionWindowDataset(directory, 4, split, val_fraction=0.25, use_latent=True)
                          for split in ("train", "val")]
            self.assertTrue(set(train.episode_ids).isdisjoint(val.episode_ids))
            self.assertEqual({int(k) % 2 for k in val.episode_ids}, {0, 1})
            self.assertEqual(len(val), 14)
            item = val[7]
            np.testing.assert_array_equal(item["features"][:, 0], np.arange(4))
            np.testing.assert_array_equal(item["policy_latent"], [3])
            np.testing.assert_allclose(item["delta_body"], [3, 0, 0, 0, 0, 0], atol=1e-6)
            with self.assertRaises(ValueError):
                write_episode(directory, "bad", "flat", "zupt", **dict(args, vel_body=np.ones((9, 3))))
        same = {"episode_id": "x", "terrain": "flat", "policy": "zupt"}
        with self.assertRaises(ValueError):
            split_episodes([same, same], 0.2, 42)

    def test_cpu_import_boundary(self):
        code = ("import sys; from embodied_navigation.localization_mapping.proprio_observer "
                "import contract, dataset, b6_bridge, model, batch_policy, training; "
                "assert 'torch' not in sys.modules and 'isaaclab' not in sys.modules")
        subprocess.run([sys.executable, "-B", "-c", code], check=True)

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_motion_loss_descent(self):
        exercise_loss_descent(self)
