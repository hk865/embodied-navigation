"""覆盖迟发布、运动门槛、原始索引、实体断续和真值评分射线边界。"""

import unittest

import numpy as np

from evaluate import annotate, detection, frame_scores, event_group
from infer import Motion, cutoff_ns, motion_reason
from revisit import crossed


class CausalityTest(unittest.TestCase):
    def test_cutoff(self):
        # 图像偏移一渲染帧时，等覆盖样本，绝不能把下一扫末的位姿拿来补本扫。
        poses = np.array([1_400_000_000, 1_516_666_667, 1_600_000_000])
        self.assertIsNone(cutoff_ns(1_300_000_000, poses))
        self.assertEqual(cutoff_ns(1_400_000_000, poses), 1_516_666_667)
        self.assertIsNone(cutoff_ns(1_400_000_000, poses[[0, 2]]))
        self.assertIsNone(cutoff_ns(1_600_000_000, poses))

    def test_third_measurement_only(self):
        tracker = Motion()
        for i in range(3):
            end = 1_000_000_000 + i*100_000_000
            cloud = np.array([[0.1*i, 0.05*j, 1.] for j in range(4)]*2)
            code, _ = tracker.segment(cloud, end, end+100_000_000)
            self.assertTrue(np.all(code == (1 if i == 2 else -1)))
        empty, _ = tracker.segment(np.empty((0, 3)), 1_300_000_000, 1_400_000_000)
        self.assertEqual(len(empty), 0)

    def test_motion(self):
        a = (0, np.array([0., 0.]))
        b = (100_000_000, np.array([.2, 0.]))
        c = (200_000_000, np.array([.1, 0.]))
        self.assertEqual(motion_reason([a, b, c]), "turn")
        self.assertEqual(motion_reason([a, b, (400_000_000, c[1])]), "gap")
        self.assertEqual(motion_reason([a, b, (200_000_000, a[1])]), "slow")


class ScoreTest(unittest.TestCase):
    def test_ambiguous_index_and_windows(self):
        y = np.ones(4, dtype=np.int8)
        annotate(y, np.array([2, 6, 8]), 4)
        np.testing.assert_array_equal(y, [1, 1, -2, 1])
        phases, gap = event_group(np.array([3.6, 3.66, 7.9, 8.2, 12.]), 3.5)
        np.testing.assert_array_equal(phases, [0, 1, 0, 2, 0])
        np.testing.assert_array_equal(gap, [0, 0, 1, 0, 0])

    def test_id_delay_and_gaps(self):
        y = np.array([1, 1, 1, 1, 0, -2, -1])
        rows = []
        for i, tid in enumerate([0, 3, 5, 0, 4]):
            ns = i*100_000_000 + np.arange(7)
            pred = np.full(7, tid > 0)
            rows.extend(frame_scores("s", i, "first", np.ones(7, bool), ns, y, [pred]*3,
                                     np.full(7, tid), int(ns[0])+200_000_000))
        self.assertEqual(rows[-1]["tp"], 4)
        self.assertEqual(rows[-1]["fp"], 1)
        self.assertEqual(rows[-1]["excluded"], 2)
        stats = detection(rows, arm="moving")
        self.assertEqual((stats["delay_ms"], stats["gaps"], stats["id_changes"]), (300., 1, 1))

    def test_finite_beams(self):
        centers = np.array([[1., 0, 0], [1.9, 0, 0], [-1., 0, 0], [1., .08, 0], [3., 0, 0]])
        origins = np.array([[0., 0, 0], [.01, -.01, 0]])
        rays = np.array([[2., 0, 0], [2., 0, 0]])
        self.assertEqual(list(crossed(centers, origins, rays)), [0])


if __name__ == "__main__":
    unittest.main()
