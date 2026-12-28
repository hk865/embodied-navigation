"""把行人实动、视线重获与关节原地动画分开计量。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.performance import mobility_summary


class MobilityTests(unittest.TestCase):
    def test_return_uses_maximum_excursion_and_counts_seen_people_once(self):
        root = np.zeros((3, 2, 3))
        root[1, 0] = [0., -1., .38]
        root[1, 1, 2] = 1.2
        labels = np.array([["walk", "wave"], ["turn", "idle"], ["walk", "sit"]])
        m = mobility_summary(dict(root=root, labels=labels), dict(acquisitions=[3, 0]))
        self.assertFalse(m["all_fixed"])
        self.assertEqual(m["saw_robot"], 1)
        self.assertEqual(m["sight_entries"], 3)
        self.assertEqual(m["stationary"], 1)
        self.assertEqual(m["moved_one_m"], 1)
        self.assertEqual(m["total_m"], 2.)
        self.assertEqual(m["label_transitions"], [2, 2])

    def test_fixed_unknown_and_incomplete_evidence_are_distinct(self):
        labels = np.array([["idle"], ["wave"]])
        self.assertIsNone(mobility_summary(dict(labels=labels), {}))
        rows = dict(root=np.zeros((2, 1, 3)), labels=labels)
        self.assertTrue(mobility_summary(rows, {})["all_fixed"])
        with self.assertRaises(ValueError):
            mobility_summary(rows, dict(acquisitions=[]))
        rows["root"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            mobility_summary(rows, {})
