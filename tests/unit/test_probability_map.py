"""核验同源去重、分片、读快照、跨格重投影及派生状态失效。"""
from dataclasses import replace
import math
import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize, packed
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes
from embodied_navigation.localization_mapping.probability_map.probability import binary_scores, depth_scores
from embodied_navigation.localization_mapping.probability_map.records import (
    Belief, Evidence, FactorRef, ObsKey, ObservationUse, PatchRef, SupportKey,
)
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap


class MapTest(unittest.TestCase):
    def setUp(self):
        pts = np.array([[.01+.02*i, .01+.02*j, .125] for i in range(3) for j in range(3)])
        self.scans = Scans("fixture", np.array([0]), np.eye(4)[None], np.array([0, 9]),
                           np.array([42]), np.array([0]), np.zeros_like(pts), pts,
                           np.arange(9), np.arange(9))
        self.store = ProbabilityMap(.02)
        edit = self.store.edit()
        self.key, = materialize(edit, self.scans, 0, 1, fit_planes(pts, .25),
                                Belief(.8, .6, 1000000000, "fixed"))
        self.view = self.store.publish(edit).view
        self.s = self.view.supports[self.key]
        self.obs = next(iter(self.view.observations))
        self.event = Evidence(self.view.read(self.key), "first", (self.obs,), True,
                              "pass", (0., 0.), math.log(.1))

    def test_same_source_replay_and_replacement(self):
        edit = self.store.edit()
        edit.evidence(self.event)
        edit.evidence(self.event)
        view = self.store.publish(edit).view
        self.assertAlmostEqual(view.belief(self.key).existence, 2/7)
        self.assertEqual(view.belief(self.key).stability, .6)
        edit = self.store.edit()
        for outcome in ("occluded", "unknown", "pass"):
            edit.evidence(replace(self.event, read=view.read(self.key), outcome=outcome,
                                  opportunity=outcome != "pass"))
            self.assertEqual(edit.freeze().view.belief(self.key).existence, .8)
        self.assertEqual(self.view.belief(self.key).existence, .8)

    def test_parent_projection_cannot_be_an_independent_measurement(self):
        edit = self.store.edit()
        projection = ObsKey(self.obs.frame, "projected", 9)
        edit.observe(replace(self.view.observations[self.obs], key=projection, parents=(self.obs,)))
        edit.evidence(self.event)
        with self.assertRaises(ValueError):
            edit.evidence(replace(self.event, group="again", sources=(projection,)))
        edit.evidence(replace(self.event, group="second", sources=(replace(self.obs, sample=2),)))
        self.assertAlmostEqual(self.store.publish(edit).view.belief(self.key).existence, 1/26)

    def test_source_shared_by_two_supports(self):
        edit = self.store.edit()
        other = replace(self.key, part=1)
        edit.put(replace(self.s, key=other, offset=(.1, 0.)))
        view = self.store.publish(edit).view
        edit = self.store.edit()
        edit.evidence(replace(self.event, read=view.read(self.key)))
        edit.evidence(replace(self.event, read=view.read(other), outcome="hit", existence_llr=.6))
        result = self.store.publish(edit).view
        self.assertLess(result.belief(self.key).existence, .8)
        self.assertGreater(result.belief(other).existence, .8)

    def test_revision_moves_index_and_reprojects(self):
        edit = self.store.edit()
        edit.evidence(self.event)
        old = self.store.publish(edit).view
        edit = self.store.edit()
        pose = np.eye(4)
        pose[0, 3] = .5
        edit.revise(self.obs.frame, pose)
        change = self.store.publish(edit)
        view = change.view
        self.assertEqual(change.invalidated, ((self.key, "first"),))
        self.assertEqual(view.belief(self.key).existence, .8)
        self.assertEqual(view.candidates((0, 0, 0), (.1, .1, .2)), ())
        self.assertEqual(old.candidates((0, 0, 0), (.1, .1, .2)), (self.key,))
        self.assertEqual(view.candidates((.5, 0, 0), (.6, .1, .2)), (self.key,))
        self.assertEqual(len(view.grid), 9)
        _, planes = packed(view)
        expected = fit_planes(self.scans.xyz + [.5, 0, 0], .25)
        np.testing.assert_allclose(planes.center, expected.center)
        np.testing.assert_allclose(planes.scatter, expected.scatter, atol=1e-14)
        self.assertEqual(view.frames[self.obs.frame].revision, 1)
        self.assertEqual(view.source_views(self.key), (self.obs.frame,))

    def test_generation_and_snapshot(self):
        edit, concurrent = self.store.edit(), self.store.edit()
        edit.retire(self.view.read(self.key))
        edit.retire(self.view.read(self.key))
        self.store.publish(edit)
        with self.assertRaises(ValueError):
            self.store.publish(concurrent)
        edit = self.store.edit()
        with self.assertRaises(ValueError):
            edit.put(self.s)
        new = replace(self.key, generation=1)
        edit.put(replace(self.s, key=new))
        self.store.publish(edit)
        with self.assertRaises(ValueError):
            self.store.edit().evidence(self.event)
        with self.assertRaises(TypeError):
            self.view.supports[self.key] = None

    def test_split_geometry_and_generation(self):
        for generation in (0, 1):
            edit = self.store.edit()
            key = SupportKey("fixture", 0, generation, 1)
            edit.put(replace(self.s, key=key, geometry=replace(self.s.geometry, center=(0., 0., 1.))))
            with self.assertRaises(ValueError):
                self.store.publish(edit)
            self.assertIs(self.view, self.store.view)

    def test_patch_and_actual_use(self):
        patch = PatchRef(self.obs.frame, "image", "valid", "pinhole", (0., 0., 1.), (self.obs,))
        edit = self.store.edit()
        read = self.view.read(self.key)
        edit.replace_support(read, replace(self.s, patches=(patch,)))
        factor = FactorRef("update", "prior", (self.obs,), (read,), "used", "pose", "grp", (1,))
        edit.record_use(ObservationUse(self.obs, ((None, 1.),), ((self.key, 1.),), factor))
        view = self.store.publish(edit).view
        self.assertTrue(view.supports[self.key].patches[0].valid)
        edit = self.store.edit()
        edit.revise(self.obs.frame, np.eye(4))
        view = self.store.publish(edit).view
        self.assertFalse(view.supports[self.key].patches[0].valid)
        self.assertEqual(view.uses[self.obs].factor, factor)

    def test_scoring_denominator(self):
        scores = binary_scores([.8, .5, np.nan, .3], [1, 0, 1, np.nan])
        self.assertEqual(scores["coverage"], 2/3)
        self.assertAlmostEqual(scores["brier"], .145)
        scores = depth_scores([4, np.nan, 6], [4, 3, np.nan])
        self.assertEqual(scores["hit_rate"], .5)
