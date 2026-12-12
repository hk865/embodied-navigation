"""检验共享预测的接触创新、窗口身份与跨窗滑移协方差。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.b6_bridge import (
    adapt_imm_or_lidar_prior, condition_adjacent_window, contact_measurement,
)
from embodied_navigation.localization_mapping.proprio_observer.contract import ProprioMotionPrior
from embodied_navigation.localization_mapping.proprio_observer.joint_ekf import ColoredSlipEkf12D


class SlamProprioWindowTest(unittest.TestCase):
    def test_window_cross_covariance_and_ou(self):
        model = ColoredSlipEkf12D(dt=0.1, slip_tau_s=0.5)
        model.P[3, 4] = model.P[4, 3] = 0.1
        model.P[3, 9] = model.P[9, 3] = 0.01
        start = model.P.copy()
        model.begin_window(0)
        predict = (np.zeros(3), np.zeros(3), np.zeros(3), np.eye(3))
        model.predict(*predict)
        end = model.P.copy()
        window = model.finish_window(100_000_000)
        transition = np.eye(12)
        transition[:3, 3:6] = np.eye(3) * model.dt
        transition[:3, 6:9] = -np.eye(3) * model.dt**2 / 2
        transition[3:6, 6:9] = -np.eye(3) * model.dt
        transition[9:, 9:] *= np.exp(-0.1 / 0.5)
        np.testing.assert_allclose(window.endpoint_cross, transition @ start)
        self.assertGreater(window.covariance_W[0, 1], 0.0)
        model.begin_window(window.window_end_ns)
        model.predict(*predict)
        next_window = model.finish_window(200_000_000)
        expected = ((transition - np.eye(12)) @ (end - transition @ start))[:3, :3]
        np.testing.assert_allclose(next_window.cross_previous_W, expected)
        self.assertGreater(next_window.cross_previous_W[0, 1], 0.0)
        jac = np.eye(3)
        residual = np.ones(3)
        row, delta, noise = condition_adjacent_window(window, next_window, jac, jac, residual, residual)
        joint = np.block([[window.covariance_W, next_window.cross_previous_W.T],
                          [next_window.cross_previous_W, next_window.covariance_W]])
        rows = np.vstack([jac, jac])
        np.testing.assert_allclose(np.linalg.inv(window.covariance_W) + row.T @ np.linalg.solve(noise, row),
                                   rows.T @ np.linalg.solve(joint, rows))
        np.testing.assert_allclose(row @ residual, delta)

    def test_contact_consumed_once_and_only_with_cross_covariance(self):
        model = ColoredSlipEkf12D()
        model.predict(np.zeros(3), np.zeros(3), np.zeros(3), np.eye(3))
        prior = model.P.copy()
        kwargs = dict(window_start_ns=0, window_end_ns=20_000_000, observation_ids=("leg:8",))
        args = (np.array([0.1, -0.1, 0.2]), np.eye(3) * 0.1, np.eye(3))
        self.assertIsNone(model.update_contact(*args, contact=False, **kwargs))
        innovation = model.update_contact(*args, contact=True, **kwargs)
        posterior = model.P.copy()
        self.assertIsNone(model.update_contact(*args, contact=True, **kwargs))
        np.testing.assert_array_equal(model.P, posterior)
        p_pose = np.eye(6)
        p_pose[3:, 3:] = prior[:3, :3]
        cross = np.zeros((6, 12))
        cross[3:] = prior[:3]
        information, gradient = contact_measurement(innovation, p_pose, cross)
        combined = np.linalg.solve(np.linalg.solve(p_pose, np.eye(6)) + information, np.eye(6))
        np.testing.assert_allclose(combined[3:, 3:], posterior[:3, :3], atol=1e-12)
        np.testing.assert_array_equal(information[:3], 0.0)
        np.testing.assert_allclose((-combined @ gradient)[3:], model.x[:3], atol=1e-12)
        np.testing.assert_array_equal(contact_measurement(innovation, p_pose, None)[0], np.zeros((6, 6)))
        kwargs.update(window_start_ns=20_000_000, window_end_ns=40_000_000)
        self.assertIsNone(model.update_contact(*args, contact=True, **kwargs))

    def test_bridge_preserves_off_diagonal(self):
        covariance = np.eye(6)
        covariance[0, 1] = covariance[1, 0] = 0.5
        prior = ProprioMotionPrior(np.eye(4), np.zeros(3), np.ones(3), np.ones(6), 0.2, "walk",
                                   True, 200, window_start_ns=100, cov_delta_full=covariance)
        residual = np.array([1., 1., 0., 0., 0., 0.])
        result = adapt_imm_or_lidar_prior(prior, np.eye(4), 100, residual, np.zeros(6))
        self.assertAlmostEqual(result.weight, np.exp(-2/3))
        with self.assertRaises(ValueError):
            adapt_imm_or_lidar_prior(prior, np.eye(4), 90, residual, np.zeros(6))
