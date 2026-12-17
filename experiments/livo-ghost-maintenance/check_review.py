"""用可手算的射线、叶面和状态转移检查复评。"""
from pathlib import Path
import sys
import unittest

import numpy as np

from counterfactual import classify, table
from independent import visibility
from embodied_navigation.localization_mapping.probability_map import map_query as mq


class Review(unittest.TestCase):
    def test_nearest_identity(self):
        # 同一路径有前后两层，两个方向应当各自命中第一层。第三束穿出足迹。
        planes = np.array([[x, .2, .2, 1, 0, 0, x, .25, .25, .25, .065, 6]
                           for x in (2.25, 1.25)], dtype=np.float32)
        origins = np.array([[0., .2, .2], [3., .2, .2], [0., .48, .48]])
        rays = np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
        read = mq.renderer(LIB, True)
        depth, ids = read(planes, .5, origins, rays)
        np.testing.assert_array_equal(ids, [1, 0, -1])
        np.testing.assert_allclose(depth, [1.25, .75, np.nan])
        np.testing.assert_array_equal(depth, mq.renderer(LIB)(planes, .5, origins, rays))
        self.assertTrue((read(planes[:0], .5, origins, rays)[1] == -1).all())

    def test_grouped_evidence(self):
        ids = np.array([0, 0, 1, -1, 0, 1, 1, 1])
        e = np.array([.5, 0., -.8, np.nan, .31, .32, .4, .9])
        hit, free = visibility(ids, e, np.array([True]*7+[False]), [0, 4, 7, 8], 2)
        np.testing.assert_array_equal(hit, [1, 0])
        np.testing.assert_array_equal(free, [1, 1])

    def test_unknown_and_lost(self):
        y = classify(np.array([1., 2., np.nan, 1.5]), np.ones(4), np.full(4, 2))
        np.testing.assert_array_equal(y, [0, 1, 2, 3])
        row = table("test", "all", "C2", np.array([1, 0, 0, 0]), y, np.array([-1, 1, -1, 0]))
        self.assertEqual(row["ghost_to_unknown"], 1)
        self.assertEqual(row["background_to_ghost"], 1)
        self.assertEqual(row["ghost_to_background"], 1)
        self.assertEqual(row["later_n"], 2)
        self.assertEqual(row["later_from_ghost"], 0)


if __name__ == "__main__":
    LIB = Path(sys.argv.pop())
    unittest.main()
