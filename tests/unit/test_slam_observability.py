"""验证位姿和面切空间雅可比、原点变换、退化谱与发布契约。"""

import json
import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np

from embodied_navigation.common.geometry.lie import so3_exp
from embodied_navigation.localization_mapping.backend.observability import (
    GeometryMatrices, MOMENT_COLS, MOMENT_ROWS, PlaneModel, SubspaceHysteresis, geometry_spectrum, icp_from_native,
    native_from_graph, plane_linearization, plane_tangent, predicted_point_covariance,
    schur_plane, tangent_scale,
)
from embodied_navigation.localization_mapping.backend.pose_health import PoseHealth
from embodied_navigation.localization_mapping.backend.registration import IcpResult
from embodied_navigation.localization_mapping.backend.verifier import LoopVerifierGate
from embodied_navigation.localization_mapping.backend.surfaces import historical_plane_covariance


class ObservabilityTests(unittest.TestCase):
    def test_pose_and_shared_plane_finite_differences(self):
        rng = np.random.default_rng(833)
        T = np.eye(4)
        T[:3, :3] = so3_exp([0.35, -0.1, 0.6])
        T[:3, 3] = [19, -37, 11]
        normal = np.array([2., 3., 1.]) / np.sqrt(14.)
        plane = PlaneModel("wall", np.array([18., -28., 10.]), normal, np.eye(3))
        tangent = plane_tangent(normal)
        points_B = rng.normal(size=(12, 3)) @ so3_exp([-.2, .3, .4]).T + [.3, .4, -.7]
        homogeneous = np.column_stack((points_B, np.ones(len(points_B))))
        jac, latent, residual = plane_linearization(T, plane)

        def evaluate(y, eta):
            xi = tangent_scale() @ y
            R = T[:3, :3] @ so3_exp(xi[:3])
            n = normal + tangent @ eta[:2]
            n /= np.linalg.norm(n)
            return (points_B @ R.T + T[:3, 3] + xi[3:] - plane.center_W) @ n - eta[2]

        step = 1e-5
        np.testing.assert_allclose(homogeneous @ residual, evaluate(np.zeros(6), np.zeros(3)), atol=1e-13)
        for perturb in np.eye(6):
            delta = evaluate(step * perturb, np.zeros(3)) - evaluate(-step * perturb, np.zeros(3))
            np.testing.assert_allclose(homogeneous @ jac @ perturb, delta / (2 * step), atol=1e-8)
        for perturb in np.eye(3):
            delta = evaluate(np.zeros(6), step * perturb) - evaluate(np.zeros(6), -step * perturb)
            np.testing.assert_allclose(homogeneous @ latent @ perturb, delta / (2 * step), atol=1e-8)

    def test_reference_change_and_pose_cross_covariance(self):
        R = so3_exp([.3, .7, -.2])
        p = np.array([2., -3., .5])
        offset = np.array([400., -120., 90.])
        n = np.array([.6, 0., .8])
        expected = np.r_[np.cross(p, R.T @ n), n]
        icp = np.r_[n, np.cross(R @ p - offset, n)]
        np.testing.assert_allclose(icp @ icp_from_native(R, offset), expected, atol=1e-12)
        np.testing.assert_allclose(expected @ native_from_graph(R), np.r_[R.T @ n, np.cross(p, R.T @ n)])
        L = np.eye(6)
        L[3, 1] = .6
        pose_prior = L @ L.T
        measured = predicted_point_covariance(p, R, np.eye(3) * .03, pose_prior)
        directional = n @ measured @ n
        self.assertAlmostEqual(directional, .03 + expected @ pose_prior @ expected)
        self.assertGreater(abs(directional - (.03 + expected @ np.diag(np.diag(pose_prior)) @ expected)), .1)

    def test_dense_joint_noise_matches_shared_schur_and_gradient(self):
        rng = np.random.default_rng(91)
        J, A, r = rng.normal(size=(12, 6)), rng.normal(size=(12, 3)), rng.normal(size=12)
        variances = rng.uniform(.3, 1.1, len(r))
        Q = rng.normal(size=(3, 3))
        Q = Q @ Q.T + np.eye(3)
        H, g, independent = schur_plane(J, A, 1 / variances, np.linalg.inv(Q), r)
        R = np.diag(variances) + A @ Q @ A.T
        np.testing.assert_allclose(H, J.T @ np.linalg.solve(R, J), atol=1e-12)
        np.testing.assert_allclose(g, J.T @ np.linalg.solve(R, r), atol=1e-12)
        matrices = GeometryMatrices.assemble(H, independent, g, np.eye(6) * 4,
                                             auxiliary_information=np.eye(6) * 2, damping=3.)
        np.testing.assert_allclose(matrices.total - H, 9 * np.eye(6), atol=1e-12)
        self.assertGreater(np.trace(independent - H), 1.)

    def test_ground_and_corridor_subspaces(self):
        rng = np.random.default_rng(404)
        points = np.column_stack([rng.normal(size=(32, 3)), np.ones(32)])
        ground = PlaneModel("ground", np.zeros(3), [0, 0, 1], np.eye(3) * 1e5)
        wall = PlaneModel("side", np.zeros(3), [0, 1, 0], np.eye(3) * 1e5)

        def info(plane):
            pose, latent, residual = plane_linearization(np.eye(4), plane)
            return schur_plane(points @ pose, points @ latent, np.ones(32), plane.prior_precision,
                               points @ residual)[0]

        floor = info(ground)
        floor_spectrum = geometry_spectrum(floor, epsilon_d=1., coverage_complete=True)
        self.assertEqual(floor_spectrum.effective_rank, 3)
        np.testing.assert_allclose(floor_spectrum.weak_projector, np.diag([0, 0, 1, 1, 1, 0]), atol=1e-12)
        corridor = geometry_spectrum(floor + info(wall), epsilon_d=1., coverage_complete=True)
        self.assertEqual(corridor.status, "degenerate")
        np.testing.assert_allclose(corridor.weak_projector, np.diag([0, 0, 0, 1, 0, 0]), atol=1e-12)
        self.assertEqual(geometry_spectrum(floor, epsilon_d=1., coverage_complete=False).status, "insufficient_coverage")

    def test_hysteresis_handles_near_repeated_roots_drop_and_duplicate(self):
        hold = SubspaceHysteresis(max_gap_ns=10)
        for i, angle in enumerate([0., 1.8, -.9]):
            R = np.eye(6)
            R[:2, :2] = so3_exp([0, 0, angle])[:2, :2]
            H = R @ np.diag([.01, .011, 5., 5., 5., 5.]) @ R.T
            weak = geometry_spectrum(H, epsilon_d=1., coverage_complete=True)
            self.assertEqual(hold.update(weak, i), i == 2)
            self.assertEqual(hold.update(weak, i), i == 2)
        strong = geometry_spectrum(np.eye(6) * 1.6, epsilon_d=1., coverage_complete=True)
        for t in range(3, 8):
            self.assertEqual(hold.update(strong, t), t < 7)
        for t in range(8, 11):
            self.assertEqual(hold.update(weak, t), t == 10)
        rotated = geometry_spectrum(np.diag([3., 3., .01, .01, 3., 3.]), epsilon_d=1., coverage_complete=True)
        self.assertFalse(hold.update(rotated, 11))
        self.assertFalse(hold.update(weak, 30))

    def test_rank_and_cross_term_follow_mixed_weak_direction(self):
        T = np.eye(4)
        T[:3, :3] = so3_exp([-.6, .4, .1])
        vec = np.array([1., 0, 0, 0, 1., 0]) / np.sqrt(2)
        H = 150 * (np.eye(6) - np.outer(vec, vec))
        res = IcpResult(T, 1., .01, True, hessian=H)
        self.assertEqual(res.effective_rank, 5)
        self.assertEqual(res.weak_directions.shape, (1, 6))
        config = type("Config", (), dict(xicp_cond_floor=.001, xicp_min_scale=.1,
                                         min_translation_observability=.02))()
        gate = LoopVerifierGate(type("Session", (), dict(config=config))())
        self.assertIn("5/6", gate.degeneracy_rejection_reason(res))
        info, weak = gate.modulate_loop_information(np.eye(6), H, T[:3, :3])
        self.assertTrue(weak)
        self.assertGreater(np.linalg.norm(info[:3, 3:]), .1)
        self.assertGreater(np.linalg.eigvalsh(info)[0], 0)

    def test_health_contract_is_immutable_and_json_compatible(self):
        gains = {"texture": 0.18}
        pose = np.eye(4)
        health = PoseHealth(11, 12, 20, 1, 5, "world", pose, aid_gains=gains, tracking_status_after_aid="lost")
        gains["texture"] = 9
        pose[0, 0] = 7
        self.assertEqual(health.T_world_body[0][0], 1)
        self.assertEqual(health.aid_gains["texture"], .18)
        self.assertEqual(json.loads(json.dumps(health.as_dict()))["recommended_action"], "active_relocalize_spin")
        with self.assertRaises(FrozenInstanceError):
            health.stamp_ns = 88
        with self.assertRaises(TypeError):
            health.aid_gains["texture"] = 0
        with self.assertRaises(ValueError):
            PoseHealth(1, 2, None, 0, 0, "world", np.eye(4), covariance_valid=True)


    def test_historical_covariance_is_invariant_to_anchor_chart_and_world_origin(self):
        points = np.array([[1., 2., 0.], [-1., 2., 0.], [1., -2., 0.], [-1., -2., 0.]])
        center = np.array([.5, .35, -.5])
        normal = np.array([0., 0., 1.])
        tangent = plane_tangent(normal)
        row = np.column_stack((points @ tangent, -np.ones(len(points))))
        noise = .03
        expected = np.linalg.inv(2 * row.T @ row/len(row)) * noise**2
        for shift in (np.zeros(3), np.array([301., 40., -900.])):
            transforms, contributions = {}, []
            for i in range(2):
                pose = np.eye(4)
                pose[:3, :3] = so3_exp([i*.4, .3, -.7])
                pose[:3, 3] = np.array([2., 1., -.2])*i
                local = (points + center - pose[:3, 3]) @ pose[:3, :3]
                q = np.column_stack((local, np.ones(4)))
                moment = q.T @ q
                transforms[str(i)] = pose
                transforms[str(i)][:3, 3] += shift
                contributions.append(SimpleNamespace(contribution_id=str(i), anchor_id=str(i),
                    evidence=SimpleNamespace(capture_id="scan"+str(i)), moment10=moment[MOMENT_ROWS, MOMENT_COLS]))
            surface = SimpleNamespace(center_W=center+shift, normal_W=normal, plane_cov=None,
                                      contributions=(*contributions, contributions[0]))
            snapshot = SimpleNamespace(anchors=transforms)
            np.testing.assert_allclose(historical_plane_covariance(surface, snapshot, noise), expected, atol=1e-12)
            # 重复同一采集跨锚投影时，仅有一个独立来源。
            contributions[1].evidence.capture_id = contributions[0].evidence.capture_id
            self.assertIsNone(historical_plane_covariance(surface, snapshot, noise))
