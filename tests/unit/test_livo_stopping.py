"""验证无测量、前景遮挡和已停止观测的处理。"""
import unittest
import numpy as np
from embodied_navigation.localization_mapping.probability_map.stopping import classify, decide, policy


class StopTest(unittest.TestCase):
    def test_front(self):
        end = np.array([[1., 0, 0], [3., 0, 0], [0, 2., 0]])
        pt = np.array([[2., 0, 0], [0, 2., 0], [0, 1., 0], [0, 0, 1.]])
        np.testing.assert_array_equal(classify(pt, np.zeros_like(end), end), [0, 1, -1, 0])

    def test_stop(self):
        times = np.arange(1, 31)*.1
        votes = np.ones((2, 30), int)
        votes[0] = 0
        votes[1, 7:] = -1
        for arm in ("fixed", "groups", "risk", "sprt"):
            flag, delay, n = decide(votes, times, arm)
            np.testing.assert_array_equal(flag, [0, 1])
            self.assertEqual(n[0], 0)
            self.assertLessEqual(delay[1], .71)

    def test_cost(self):
        self.assertTrue(policy(wait=1.).all())
        self.assertFalse(policy()[0, 10])
