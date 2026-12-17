"""通过解析轨迹核对刚体对齐、位移尺度、回程、时间缺口和静动分组。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from score import contrast, evaluate, sample_pair


def example():
    t = np.arange(61)/10
    p = np.column_stack((np.sin(t), np.cos(t), .1*t))
    q = Rotation.from_euler("z", .5*t)
    return np.column_stack((t, p, q.as_quat()))


class MotionScoreTests(unittest.TestCase):
    def test_rigid(self):
        truth = example()
        change = Rotation.from_rotvec([.3, -.2, .25])
        moved = truth.copy()
        moved[:, 1:4] = change.apply(truth[:, 1:4]) + [.4, -1.2, 2.5]
        moved[:, 4:] = (change * Rotation.from_quat(truth[:, 4:])).as_quat()
        row, error = evaluate(truth, moved)
        self.assertEqual((row["pairs1s"], row["pairs5s"]), (51, 11))
        for key in ("ate_mm", "initial_mm", "end_mm", "rpe1s_mm", "rpe1s_deg", "rpe5s_mm"):
            self.assertLess(row[key], 1.e-9)
        np.testing.assert_allclose(error, 0, atol=1.e-9)

    def test_scale_is_not_fitted(self):
        t = example()
        t[:, 1] = t[:, 0]
        t[:, 2:4] = 0
        t[:, 4:] = [0., 0., 0., 1.]
        p = t.copy()
        p[:, 1] *= 1.1
        row, _ = evaluate(t, p)
        self.assertAlmostEqual(row["ate_mm"], np.std(t[:, 0])*100)
        self.assertAlmostEqual(row["end_mm"], 600.)
        self.assertAlmostEqual(row["rpe1s_mm"], 100.)
        self.assertAlmostEqual(row["rpe5s_mm"], 500.)

    def test_common(self):
        p = example()
        gt = np.delete(p, [3, 4], axis=0)
        # 严格取两次发布交集，且不沿大于 0.16 s 的真值间隙插值。
        truth, tracks = sample_pair(gt, dict(ref=p[1:], B1=p[:-1]))
        self.assertEqual(len(truth), len(p)-4)
        np.testing.assert_array_equal(tracks["ref"], tracks["B1"])
        np.testing.assert_allclose(tracks["ref"], truth, atol=1.e-12)

    def test_cross_scenes(self):
        t = example()
        def arm(v):
            return {"ate_mm": v}
        a = dict(lio=(t[:, 0], dict(ref=arm(6.), B1=arm(5.))))
        b = dict(lio=(t[:, 0], dict(ref=arm(12.), B1=arm(8.))))
        pair = dict(static=a, walk=b)
        row = contrast("room", "lio", pair, True)
        self.assertEqual(row["static_mechanism_mm"], -1.)
        self.assertEqual(row["walk_mechanism_mm"], -4.)
        self.assertEqual(row["interaction_mm"], -3.)
        self.assertIsNone(contrast("room", "lio", pair, False)["interaction_mm"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
