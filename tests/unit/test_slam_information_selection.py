"""验证条件信息选点、六向保底与唯一先验提交。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.information_selection import (
    PlaneObservation, commit_posterior, scalar_gain, select_observations,
)
from embodied_navigation.localization_mapping.backend.observability import (
    PlaneModel, geometry_spectrum, plane_linearization,
)


def surface(key, normal, *, center=(0., 0., 0.), precision=1.e4, state="verified", role="permanent"):
    return PlaneModel(key, np.asarray(center), np.asarray(normal), precision * np.eye(3), state, role)


class SelectionTests(unittest.TestCase):
    def test_scalar_gains_and_covariance(self):
        row = np.array([1., .2, -.4, 0, .8, .5])
        direction = np.array([0, 1., 0, 0, 0, 0])
        prior = np.diag([2., 3., 1., .4, 1., 1.])
        dv, dd, post = scalar_gain(prior, row, .7, direction)
        reference = np.linalg.inv(np.linalg.inv(prior) + np.outer(row, row) / .7)
        np.testing.assert_allclose(post, reference)
        self.assertAlmostEqual(dv, prior[1, 1] - post[1, 1])
        self.assertAlmostEqual(dd, .5 * (np.linalg.slogdet(prior)[1] - np.linalg.slogdet(post)[1]))

    def test_replacing_ten_moments_saturates_despite_independent_duplicates(self):
        tau2, sigma2 = .25, .01
        wall = surface("wall", [1, 0, 0], precision=1/tau2)
        obs = [PlaneObservation(str(i), np.zeros(3), wall, sigma2) for i in range(75)]
        choice = select_observations(obs + obs[:5], np.eye(4), np.eye(6), budget=80, epsilon_d=5.)
        effective = choice.geometry.effective[3, 3]
        self.assertAlmostEqual(effective, 75 / (sigma2 + 75*tau2))
        self.assertLess(effective, 1/tau2)
        self.assertAlmostEqual(choice.geometry.independent[3, 3], 75/sigma2)
        self.assertFalse(choice.early_stopped)
        self.assertEqual(len(choice.selected), 75)

    def test_scarce_registered_transverse_feature_reserved_in_corridor(self):
        side = surface("side", [0, 1, 0])
        cross = surface("door", [1, 0, 0])
        obs = [PlaneObservation(str(i), [i, 0, 0], side, .001) for i in range(20)]
        obs.append(PlaneObservation("rare", [1, .1, 0], cross, .4, rare_structure=True))
        pick = select_observations(obs, np.eye(4), np.eye(6), budget=1, epsilon_d=1.)
        self.assertEqual(pick.selected[0].observation_id, "rare")
        self.assertFalse(pick.coverage_complete)

    def test_six_direction_early_stop_uses_only_measurements(self):
        all_obs = []
        rng = np.random.default_rng(48)
        for axis in range(3):
            plane = surface(str(axis), np.eye(3)[axis])
            for i in range(15):
                p = rng.normal(size=3)
                p[axis] = 0
                all_obs.append(PlaneObservation(f"{axis}-{i}", p, plane, .01))
        result = select_observations(all_obs, np.eye(4), 1.e-5 * np.eye(6), budget=45, epsilon_d=2.)
        self.assertTrue(result.early_stopped)
        self.assertGreaterEqual(min(np.linalg.eigvalsh(result.geometry.effective)), 2.)
        self.assertLess(len(result.selected), len(all_obs))
        self.assertEqual(len(result.bucket_counts), 6)
        short = select_observations(all_obs, np.eye(4), 1.e-5 * np.eye(6), budget=5, epsilon_d=2.)
        self.assertFalse(short.early_stopped)
        self.assertLess(min(np.linalg.eigvalsh(short.geometry.effective)), 2.)
        self.assertGreater(min(np.linalg.eigvalsh(short.geometry.total)), 2.)

    def test_dense_single_commit_preserves_full_pose_cross_covariance(self):
        rng = np.random.default_rng(4)
        lower = rng.normal(size=(12, 12))
        prior = lower @ lower.T + np.eye(12)
        old_prior = prior.copy()
        observations = []
        for i in range(3):
            plane = surface(str(i), np.eye(3)[i], precision=30)
            for j in range(7):
                observations.append(PlaneObservation(f"{i}-{j}", rng.normal(size=3), plane, .2))
        choice = select_observations(observations, np.eye(4), prior[:6, :6], budget=8, epsilon_d=100.)
        independent_audit = np.zeros((12, 12))
        gradient = np.zeros(12)
        for i in range(3):
            rows = [row for row in choice.selected if row.plane.physical_group_id == str(i)]
            if not rows:
                continue
            J, A, r = plane_linearization(np.eye(4), rows[0].plane, scale_l0_m=1.)
            q = np.array([np.r_[row.point_B, 1.] for row in rows])
            dense_R = .2 * np.eye(len(rows)) + (q @ A) @ (q @ A).T / 30
            jac = q @ J
            independent_audit[:6, :6] += jac.T @ np.linalg.solve(dense_R, jac)
            gradient[:6] += jac.T @ np.linalg.solve(dense_R, q @ r)
        dx, posterior = commit_posterior(prior, choice.geometry.effective, choice.geometry.gradient)
        expected = np.linalg.inv(np.linalg.inv(prior) + independent_audit)
        np.testing.assert_allclose(posterior, expected, atol=1e-10)
        np.testing.assert_allclose(dx, -expected @ gradient, atol=1e-10)
        self.assertGreater(np.linalg.norm(dx[6:]), .01)
        np.testing.assert_array_equal(prior, old_prior)

    def test_causal_dynamic_class_removes_moving_board_bias(self):
        floor = surface("floor", [0, 0, 1])
        floor_rows = [PlaneObservation(str(i), [i/5, i/17, 0], floor, .01) for i in range(8)]
        def scan(state):
            board = surface("moving", [1, 0, 0], state=state)
            board_rows = [PlaneObservation("b"+str(i), [.8, i/7, 0], board, .01) for i in range(4)]
            choice = select_observations(floor_rows + board_rows, np.eye(4), np.eye(6), budget=16,
                                         epsilon_d=100.)
            return commit_posterior(np.eye(6), choice.geometry.effective, choice.geometry.gradient)[0]
        self.assertGreater(abs(scan("verified")[3]), .7)
        self.assertEqual(scan("tentative")[3], 0.)

    def test_noisy_point_normals_cannot_turn_one_physical_floor_into_full_rank(self):
        rng = np.random.default_rng(238)
        rows = []
        naive = np.zeros((6, 6))
        for i in range(30):
            n = np.r_[rng.normal(scale=.15, size=2), 1.]
            n /= np.linalg.norm(n)
            p = np.r_[rng.normal(size=2), 0.]
            plane = surface("same-floor", n)
            rows.append(PlaneObservation(str(i), p, plane, .001))
            j, _, _ = plane_linearization(np.eye(4), plane)
            jac = np.r_[p, 1.] @ j
            naive += np.outer(jac, jac)/.001
        choice = select_observations(rows, np.eye(4), np.eye(6), budget=30, epsilon_d=1.)
        spectrum = geometry_spectrum(choice.geometry.effective, epsilon_d=1., coverage_complete=True)
        self.assertGreater(np.linalg.eigvalsh(naive)[0], 1.)
        self.assertEqual(spectrum.effective_rank, 3)
        self.assertFalse(choice.early_stopped)

    def test_independent_noisy_patches_do_not_end_search_or_hide_floor_degeneracy(self):
        rng = np.random.default_rng(20)
        samples = []
        for i in range(10):
            normal = np.r_[rng.normal(0, .07, 2), 1.]
            normal /= np.linalg.norm(normal)
            center = np.r_[rng.normal(0, 3, 2), 0.]
            plane = PlaneModel(str(i), center, normal, np.diag([1/.09**2, 1/.09**2, 1e4]))
            for k in range(8):
                p = center + np.r_[rng.normal(size=2), 0.]
                samples.append(PlaneObservation(f"{i}:{k}", p, plane, .0025))
        pick = select_observations(samples, np.eye(4), np.eye(6), budget=len(samples), epsilon_d=.2)
        geom = pick.geometry
        nominal = geometry_spectrum(geom.effective, epsilon_d=.2, coverage_complete=True)
        guarded = geometry_spectrum(geom.effective, epsilon_d=.2, coverage_complete=True,
                                    normal_noise=geom.normal_noise)
        self.assertEqual(nominal.effective_rank, 6)
        self.assertEqual(guarded.effective_rank, 3)
        self.assertFalse(pick.early_stopped)
        # 添加两个方向真实独立且精度充足的垂直墙，恢复真实六自由度支撑。
        for axis in (0, 1):
            plane = surface("wall" + str(axis), np.eye(3)[axis], precision=2e5)
            for k in range(18):
                p = rng.normal(size=3)
                p[axis] = 0.
                samples.append(PlaneObservation(f"{axis}:w:{k}", p, plane, .0025))
        recovered = select_observations(samples, np.eye(4), np.eye(6), budget=len(samples), epsilon_d=.2)
        self.assertTrue(recovered.early_stopped)
