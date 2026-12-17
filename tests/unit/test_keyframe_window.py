"""合成转身、跨格、视域遮挡、历史回取及版本推进。"""
from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes
from embodied_navigation.localization_mapping.probability_map.keyframe_window import (
    FrameCache, SpatialWindow, greedy_views,
)
from embodied_navigation.localization_mapping.probability_map.records import Eligibility
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap


def scene():
    pts = np.array([[x, y, z] for x in (1.2, 3.2, -1.2)
                    for y in (.1, .2, .3) for z in (.1, .2, .3)])
    scans = Scans("synthetic", np.arange(3), np.tile(np.eye(4), (3, 1, 1)),
                  np.arange(4)*9, np.arange(3), np.zeros(3), np.zeros_like(pts),
                  pts, np.arange(27), np.tile(np.arange(9), 3))
    store = ProbabilityMap()
    edit = store.edit()
    materialize(edit, scans, 0, 3, fit_planes(pts))
    view = store.publish(edit).view
    return store, SpatialWindow(view)


def read(window, forward=True, start=0.):
    targets = window.visible(np.array([start, .2, .2]), [[1 if forward else -1, 0, 0]])
    chosen = window.select(targets, 1)
    return targets, chosen


class WindowTest(unittest.TestCase):
    def test_reversal_occlusion_and_reactivation(self):
        store, index = scene()
        cache = FrameCache(48)
        fetch = lambda k: np.full((1, 3), float(k[1]))
        for forward, start, want in ((True, 0., 0), (False, 0., 2), (True, 1.9, 1), (True, 0., 0)):
            parts, chosen = read(index, forward, start)
            self.assertEqual(len(parts), 1)
            self.assertEqual(chosen, (("synthetic", want),))
            cache.activate(chosen, lambda k: 24, fetch)
            self.assertLessEqual(cache.size, cache.limit)
        self.assertEqual(cache.reloads, 1)
        self.assertEqual(len(store.view.frames), 3)
        self.assertEqual(cache.peak, 48)
        with self.assertRaises(ValueError):
            cache.activate(tuple(store.view.frames), lambda k: 24, fetch)

    def test_suppression_does_not_reveal_occluded_layer(self):
        store, index = scene()
        key, = read(index)[0]
        edit = store.edit()
        edit.replace_support(store.view.read(key), replace(store.view.supports[key],
                             eligibility=Eligibility(use_for_pose=False)))
        index.advance(store.view, store.publish(edit))
        self.assertFalse(read(index)[0])

    def test_revision_rebuild_and_measurement(self):
        store, index = scene()
        parts, keys = read(index)
        rows = index.export(parts, keys)
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(m.current(store.view) for m in rows))
        old = store.view
        edit = store.edit()
        pose = np.eye(4)
        pose[1, 3] = 1.1
        edit.revise(keys[0], pose)
        change = store.publish(edit)
        index.advance(old, change)
        self.assertEqual(index.links, SpatialWindow(store.view).links)
        self.assertEqual(index.cells, SpatialWindow(store.view).cells)
        self.assertEqual(read(index)[1], (("synthetic", 1),))
        self.assertFalse(rows[0].current(store.view))
        self.assertTrue(rows[0].current(old))
        with self.assertRaises(ValueError):
            index.advance(old, change)

    def test_generation_loss_rebuild_without_sources(self):
        store, index = scene()
        key, = read(index)[0]
        old = store.view
        edit = store.edit()
        edit.retire(old.read(key))
        new = replace(key, generation=key.generation+1)
        edit.put(replace(old.supports[key], key=new))
        index.advance(old, store.publish(edit))
        self.assertNotIn(key, index.links)
        self.assertEqual(read(index)[0], {new})
        self.assertEqual(index.export({new}, tuple(old.frames)), ())

    def test_coverage_ties_and_novelty(self):
        stamps = {1: 0, 2: 20, 3: 10}
        self.assertEqual(greedy_views({1: {2}, 2: {3, 4}, 3: {3, 4}}, stamps, 2), (2, 1))


if __name__ == "__main__":
    unittest.main()


class RevisionTest(unittest.TestCase):
    def test_withdrawal(self):
        from embodied_navigation.localization_mapping.probability_map.local_revision import withdraw
        rows = np.random.default_rng(15).normal(size=(25,12))
        rows[:,4] = np.arange(1,26)
        raw, new, direct = withdraw(rows, np.arange(len(rows)) < 5, .1)
        self.assertGreater(np.linalg.norm(raw-new), 1.e-5)
        np.testing.assert_allclose(new,direct,rtol=0.,atol=1.e-12)

    def test_sources_survive(self):
        from embodied_navigation.localization_mapping.probability_map.local_revision import prepare
        store, window = scene()
        before = store.view
        e = store.edit()
        key = next(iter(before.frames))
        t = np.eye(4)
        t[0,3] += .001
        e.revise(key,t)
        self.assertEqual(prepare(e),{})
        change = store.publish(e)
        window.advance(before,change)
        self.assertEqual(len(change.changed),1)
        self.assertEqual(before.observations,change.view.observations)


class IsolatedSourceTest(unittest.TestCase):
    def test_last_changed_contribution(self):
        from embodied_navigation.localization_mapping.probability_map.local_revision import prepare
        pts = np.array([[1.22,.2,.2]]+[[1.2,y,z] for y in (.06,.2,.34) for z in (.06,.2,.34)])
        s = Scans("test",np.arange(2),np.tile(np.eye(4),(2,1,1)),np.array([0,1,10]),
                  np.arange(2),np.zeros(2),np.zeros_like(pts),pts,np.arange(10),np.arange(10))
        store = ProbabilityMap()
        e = store.edit()
        materialize(e,s,0,2,fit_planes(pts))
        old = store.publish(e).view
        index = SpatialWindow(old)
        e = store.edit()
        m = np.eye(4)
        m[0,3] = .16
        e.revise(s.keyframe(0).key,m)
        held = prepare(e)
        key, = held
        self.assertEqual(len(held[key][1]),1)
        change = store.publish(e)
        index.advance(old, change)
        self.assertEqual(index.links,SpatialWindow(change.view).links)
        self.assertEqual(change.view.supports[key].revision, old.supports[key].revision+1)
        self.assertAlmostEqual(change.view.supports[key].geometry.center[0],1.2)
        self.assertNotIn(s.keyframe(0).key,change.view.by_frame)
