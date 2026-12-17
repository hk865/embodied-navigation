"""验证全局对齐、局部修改、引用追溯和同时发布。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.records import (
    FactorRef, KeyframeState, ObsKey, Observation, ObservationUse, PatchRef, Plane, Support, SupportKey,
)
from embodied_navigation.localization_mapping.probability_map.revision import RevisionStore


class RevisionTest(unittest.TestCase):
    def setUp(self):
        self.store = RevisionStore()
        self.keys = a, b = [SupportKey("office", i, 2) for i in (7, 11)]
        self.frame = ("run", 1)
        obs = [ObsKey(self.frame, "laser", i) for i in range(4)]
        zero = (0., 0., 0.)
        unit = tuple(np.eye(4).ravel())
        g = Plane(zero, (0., 0., 1.), (1., 0., 0.), (0., 1., 0.), tuple(np.eye(3).ravel()))

        def seed(edit):
            edit.frame(KeyframeState(self.frame, 1, "odom", "office", unit, unit, "cal", "raw"))
            for key in obs:
                edit.observe(Observation(key, 1, zero, zero, "ray"))
            patch = PatchRef(self.frame, "rgb", "mask", "cam", g.normal, (obs[0],))
            edit.put(Support(a, g, (.1, .1), patches=(patch,)))
            edit.put(Support(b, g, (.1, .1)))

        base = self.store.revise(self.store.read(), seed)

        def associate(edit):
            for i, key in enumerate((a, b, b, a)):
                f = FactorRef("x", "imu", (obs[i],), (base.local.read(key),),
                              "candidate" if i == 3 else "used", "pose", "u" if i == 2 else "g", (i,))
                edit.record_use(ObservationUse(obs[i], (), (), f))
        self.start = self.store.revise(base, associate)

    def test_rigid(self):
        mat = np.eye(4)
        mat[0, 3] = 3.
        after = self.store.align(self.start, mat)
        self.assertIs(after.local, self.start.local)
        self.assertEqual(after.world_odom[3], 3.)
        self.assertFalse(after.review)
        with self.assertRaisesRegex(ValueError, "过期"):
            self.store.revise(self.start, lambda e: e.retire(self.start.local.read(self.keys[0])))

    def test_retire(self):
        a, b = self.keys
        before = self.start.local
        after = self.store.revise(self.start, lambda e: e.retire(before.read(a)))
        self.assertIn(a, before.supports)
        self.assertNotIn(a, after.local.supports)
        self.assertIs(after.local.supports[b], before.supports[b])
        self.assertEqual(after.lost_patches, (a,))
        self.assertEqual([f.rows for f in after.review], [(0,), (1,)])
        self.assertEqual(after.local.uses, before.uses)

    def test_reject_failed_edit(self):
        def bad(edit):
            a, b = self.keys
            edit.retire(self.start.local.read(a))
            edit.retire(replace(self.start.local.read(b), revision=57))
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.store.revise(self.start, bad)
        self.assertIs(self.store.read(), self.start)

    def test_one_winner(self):
        barrier = Barrier(2)

        def run(key):
            def update(edit):
                edit.retire(self.start.local.read(key))
                barrier.wait()
            try:
                self.store.revise(self.start, update)
                return 1
            except ValueError as err:
                self.assertIn("过期", str(err))
                return 0

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(run, self.keys)), 1)
        self.assertEqual(len(self.store.read().local.supports), 1)
