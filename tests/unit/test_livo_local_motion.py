"""固定快照局部运动的参考系方向、支撑窗口和交互分摊。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.livo_research.local_motion import (
    measure, relative_world, split,
)


class TestLocalMotion(unittest.TestCase):
    def test_rotation_and_endpoint_origin(self):
        owner = np.array([[0, 2, 3, 0, 0, 0, 0, 1], [.1, 2, 3, 0, 0, 0, 0, 1]], dtype=float)
        query = owner.copy()
        query[:, 1:4] = [1, -2, 3]
        query[:, 4:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        r, d = relative_world(owner, query, np.array([.05]))
        point = np.array([1, -1, 3])
        np.testing.assert_allclose(r[0]@point+d[0], [3, 3, 0], atol=1e-12)
        np.testing.assert_allclose(r[0]@[0, 1, 0], [1, 0, 0], atol=1e-12)

    def test_no_extrapolation(self):
        x = np.array([[0, 1, 2, 3, 0, 0, 0, 1], [.1, 1, 2, 3, 0, 0, 0, 1]])
        with self.assertRaisesRegex(ValueError, "gap"):
            relative_world(x, x, np.array([.2]))

    def test_interaction_is_not_double_counted(self):
        x = split([0., 1., 4., 7.])
        self.assertEqual((5., 2., 2.), (x["geometry"], x["motion"], x["interaction"]))

    def test_common_support_differs_from_hit_denominator(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for i in range(4):
                paths.append(Path(tmp)/f"{i}.npz")
                np.savez(paths[-1], frames=[[1., 0., 1., 42]], offsets=[0, 2], ids=[1,2],
                         truth=[1., 1.], pred=[1., np.nan if i >= 2 else 1.])
            rows = {v["metric"]:v for v in measure(paths) if v["block"] == -1}
            self.assertEqual(1, rows["median_mm"]["common"])
            self.assertEqual(0, rows["median_mm"]["net"])
            self.assertEqual(-50., rows["coverage_pp"]["geometry"])
            self.assertEqual(-50., rows["hit_pp"]["geometry"])
            self.assertEqual(0., rows["hit_pp"]["motion"])
