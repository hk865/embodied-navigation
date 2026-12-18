"""验证评分时间门限、无尺度对齐、遮挡和留出像素口径。"""
import unittest
import numpy as np
from score import errors, location, poses, project


class EvaluationTest(unittest.TestCase):
    def test_no_gap_filling(self):
        rows = np.array([[0, 0, 0, 0], [.1, 1, 1, 1], [.4, 2, 2, 2]])
        mask, p = poses(rows, np.array([-.1, .05, .1, .2, .4, .5]))
        np.testing.assert_array_equal(mask, [False, True, True, False, True, False])
        np.testing.assert_allclose(p[1], [.5, .5, .5])

    def test_proper_rigid_alignment(self):
        t = np.arange(40) / 10
        truth = np.column_stack([t, np.sin(t), np.cos(2*t)])
        body = truth[:, [1, 2, 0]] + [0.1, 0.2, 0.3]
        self.assertLess(errors(t, truth, body)["rmse_mm"], 1e-8)
        self.assertGreater(errors(t, truth, body*2)["rmse_mm"], 1000)

    def test_coverage_and_dedup(self):
        t = np.arange(40) / 10
        truth = np.column_stack([t, t, np.sin(t), np.cos(t)])
        dup = np.insert(truth, 2, truth[1], axis=0)
        dup[2, 0] += .001
        metrics = location({"x": truth, "y": truth[:-2]}, dup)
        self.assertEqual(metrics["x"]["all"]["n"], 41)
        self.assertEqual(metrics["x"]["common"]["n"], 39)
        self.assertEqual(metrics["x"]["unique"]["n"], 38)

    def test_depth_occlusion(self):
        # 两点投向同一像素，遮挡者投票。空洞、背面、出界都不作为零误差。
        target = np.array([[1200, 0], [1600, 1200]])
        xyz = np.array([[0, 0, 2], [0, 0, 1], [1, 0, 1], [0, 0, -1], [2, 0, 1], [0, 1, 1]])
        d = project(xyz, target, np.ones(2), np.zeros(2))
        np.testing.assert_allclose(d, [np.nan, .2, np.nan, np.nan, np.nan, .6])


if __name__ == "__main__":
    unittest.main()
