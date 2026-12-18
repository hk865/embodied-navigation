"""同组图块选择的独立小矩阵算例。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.localization_mapping.livo_research.counterfactual import (
    basis, evaluate, read_frames, select, summarize,
)


class TestLivoCounterfactual(unittest.TestCase):
    def test_rank_and_fallback(self):
        weights = np.r_[np.zeros(8), np.ones(12)]
        even, weak = select(weights)
        self.assertEqual(len(weak), 13)
        np.testing.assert_array_equal(weak, np.r_[0, 8:20])
        np.testing.assert_array_equal(select(weights, False)[1], even)
        np.testing.assert_array_equal(select(np.zeros(20))[1], even)
        np.testing.assert_array_equal(select(weights[:15])[1], np.arange(15))

    def test_direction_units_and_nuisance(self):
        lam, target = basis(np.diag([.016, 16., 16., .01, 1., 1.]))
        np.testing.assert_allclose(lam, [.001, .01, 1., 1., 1., 1.])
        np.testing.assert_allclose(target@target.T, np.diag([16., 0., 0., 1., 0., 0., 0.]))

    def test_held_residual_and_marginal(self):
        # 每条有效观测 r=2，J=[1,0,…,1]。位移和曝光不能分开观测。
        row = np.zeros(60)
        j = np.r_[1., np.zeros(5), 1.]
        row[3:52] = np.outer(j, j).ravel()
        row[52:59] = 2*j
        row[59] = 4.
        fit = evaluate(np.eye(7), np.eye(7)[:, :1], np.tile(row, (20, 1)), row[None, :])
        for tag, n in (("W", 13), ("G", 13), ("O", 20)):
            self.assertAlmostEqual(fit[tag+"_loss"], 4/(1+2*n)**2)
            self.assertAlmostEqual(fit[tag+"_variance"], (n+1)/(2*n+1))

    def test_count_frames_separately_from_folds(self):
        row = dict(weak=1, time=0, held=7, overlap=.6, zero=2., G_loss=1., W_loss=1.1,
                   O_loss=.9, G_variance=.7, W_variance=.6, O_variance=.5)
        result, = summarize([row, row, dict(row, time=1, W_loss=.2)])
        self.assertEqual((result["wins"], result["var_wins"], result["folds"]), (1, 2, 3))
        self.assertAlmostEqual(result["W_ratio"], .4)

    def test_truncated_packet(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"patches.bin"
            a = np.zeros(91+60, dtype="<f8")
            a[1] = 1
            a.tofile(p)
            self.assertEqual(len(list(read_frames(p))), 1)
            for count in (90, 91, len(a)-1):
                a[:count].tofile(p)
                with self.assertRaises(ValueError):
                    list(read_frames(p))
