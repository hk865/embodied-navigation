"""固定保留与留出评分的关键边界。"""
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.keyframe_memory import (
    POLICIES, History, balanced_retrieve, classify_ray, match, retrieve, snapshots,
)
from embodied_navigation.localization_mapping.backend.memory_benchmark import grade_hits, proposals, select


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(140, dtype=float)
        self.p = np.column_stack([self.t / 100, np.zeros((len(self.t), 2))])

    def test_budget_causality(self):
        for mode in POLICIES:
            a = snapshots(mode, self.t, self.p, 17)
            b = snapshots(mode, self.t[:100], self.p[:100], 17)
            for i, ids in enumerate(a):
                self.assertEqual(len(set(ids)), min(i + 1, 32))
                self.assertLessEqual(max(ids), i)
                if i < 100:
                    np.testing.assert_equal(ids, b[i])
                if mode not in {"reservoir", "fifo"}:
                    self.assertIn(i, ids)

    def test_no_near_time_leakage(self):
        history = snapshots("fifo", self.t, self.p, 17)
        for reserve in range(3):
            chosen = select(history, self.t, np.array([49.5, 120.1]), self.p, 0., reserve)
            np.testing.assert_array_equal(chosen.max(axis=1), [46,117])
            self.assertTrue(all(len(set(row)) == 4 for row in chosen))

    def test_reindex(self):
        pool = np.arange(5)
        self.assertNotIn(4, retrieve(pool, self.p, self.p[0]))
        p = self.p.copy()
        p[4] = p[0]
        self.assertIn(4, retrieve(pool, p, self.p[0]))
        self.assertNotIn(4, retrieve(pool, self.p, self.p[0]))

    def test_bounded_support(self):
        h = History("support")
        for i in range(10):
            h.insert(i, i+.0, self.p[i])
        self.assertEqual(h.slots[0].hits, 0)
        for i in range(1, 6):
            h.insert(10+i, 20.*i, self.p[0])
        self.assertEqual(h.slots[0].hits, 3)

    def test_temporal_quota(self):
        pool = np.array([0,1,130,131,132,133])
        row = balanced_retrieve(pool, self.p, self.p[133], self.t, 133., 1)
        np.testing.assert_equal(row, [1,133,132,131])
        bad = self.p.copy()
        bad[1,0] = -10
        q = np.array([133.])
        r, hit = grade_hits(self.t, bad, q, row[None])
        self.assertEqual((r.item(), hit.item()), (True,False))
        self.assertEqual(proposals(self.t, q, self.p, bad, row[None], 0.),
                         {"suggested":1,"wrong":1,"found":0})

    def test_plane_not_line(self):
        x, y = np.mgrid[:9, :9] * .05
        cloud = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        q = np.array([[.2, .2, .02],[5., 5., 5.]])
        d, e = match(cloud, q)
        self.assertAlmostEqual(abs(e[0]), .02)
        self.assertGreater(d[1], 1.)
        self.assertTrue(np.isnan(e[1]))
        cloud[:, 1] = .2
        self.assertTrue(np.isnan(match(cloud, q)[1]).all())

    def test_only_traversal_removes(self):
        self.assertEqual(classify_ray(np.ones(5), np.array([np.nan,0.,1.,.2,2.])).tolist(),
                         ["unknown","unknown","support","occluded","cleared"])
