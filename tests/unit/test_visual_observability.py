"""视觉可观测性算子独立验证。"""

import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.localization_mapping.visual_observability import (
    blocks, photo_rows, select, solve, supported,
)


class WeakDirectionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(314)
        self.grad = self.rng.normal(size=(16, 4, 2))
        self.j = self.rng.normal(size=(16, 4, 6))
        self.h = blocks(self.j, 2., 2.)
        self.u = np.eye(6)[2]
        self.mask = np.ones(16, dtype=bool)
        self.base = np.diag([3., 3., .1, 1., 4., 6., .01])
        self.cells = np.arange(16) % 8

    def choice(self, method, budget=8):
        return select(method, self.mask, self.grad, self.cells, self.h, self.base, self.u, budget)

    def test_derivative_projection(self):
        cam = PinholeCamera(510., 495., 320., 240.)
        p = self.rng.uniform([-.5, -.5, 1.], [.5, .5, 4.], size=(16, 4, 3))

        def forward(x):
            t = se3_exp(x)
            return (cam.project(p @ t[:3, :3].T + t[:3, 3]) * self.grad).sum(-1)

        finite = np.stack([(forward(delta)-forward(-delta))/(2.e-6)
                           for delta in np.eye(6)*1.e-6], axis=-1)
        np.testing.assert_allclose(photo_rows(p, self.grad, cam), finite, atol=2.e-6)

    def test_whitening(self):
        b = np.column_stack((self.j[0], np.ones(4)))
        expected = b.T @ np.linalg.solve(4.*np.eye(4)+4., b)
        np.testing.assert_allclose(self.h[0].T @ self.h[0], expected)

    def test_zero_is_not_depth_evidence(self):
        z = np.array([1., 1., .02, 1.])
        hist = np.array([[1., 1., 0.], [1., .4, 3.], [0., 0., 0.], [1., 1.06, 1.1]])
        np.testing.assert_array_equal(supported(z, hist), [True, False, False, True])

    def test_unique_block_budget_and_reject(self):
        for method in ("grid", "norm", "weak", "conditional"):
            self.mask[:] = True
            self.assertEqual(len(set(self.choice(method))), 8)
            self.mask[:9] = False
            self.assertEqual(len(self.choice(method)), 0)
            self.mask[8] = True
            self.assertEqual(set(self.choice(method)), set(range(8, 16)))

    def test_gradient_grid(self):
        self.assertEqual(len(set(self.cells[self.choice("grid")])), 8)

    def test_marginal_information_order(self):
        indexes = list(range(16))
        h = self.base.copy()
        for choice in self.choice("conditional"):
            # 按显式消元后的标量信息比对，含共享亮度偏移。
            def marginal(i):
                k = h + self.h[i].T @ self.h[i]
                keep = np.arange(7) != 2
                return k[2, 2] - k[2, keep] @ np.linalg.solve(k[keep][:, keep], k[keep, 2])
            self.assertEqual(choice, max(indexes, key=marginal))
            h += self.h[choice].T @ self.h[choice]
            indexes.remove(choice)

    def test_joint_solution(self):
        state = self.rng.normal(size=7)
        y = self.h @ state
        for method in ("grid", "norm", "weak", "conditional"):
            got = solve(self.choice(method), self.base, self.base @ state, self.h, y)
            np.testing.assert_allclose(got, state, atol=1.e-10)
