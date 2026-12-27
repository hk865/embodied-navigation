"""验证物理时钟、旧帧、遮挡及实际图像来源均参与评分。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.native_curation import image_index, measured_tracks
from embodied_navigation.simulation.street.storefront_review import events


class NativeCurationTests(unittest.TestCase):
    def test_render_samples_cannot_substitute_physics(self):
        def body(t):
            return dict(sim_time_s=t, bodies={"/Parcel": dict(xyz_m=[2, 1, t], xyzw=[0, 0, 0, 1])})

        for values in ((0.02, 0.02), (0.02, 0.12), (0.02, 0.03), (0.025, 0.02)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                measured_tracks(map(body, values), "parcel")
        time, tracks, rotations = measured_tracks(map(body, [0.02, 0.025]), "keep")
        self.assertEqual(list(time), [20_000_000, 25_000_000])
        np.testing.assert_allclose(tracks["Parcel"][:, 2], [0.02, 0.025])
        np.testing.assert_array_equal(rotations[0], np.eye(3))

    def test_image_time_is_never_chosen_by_overlap(self):
        times = np.arange(4) * 5_000_000 + 20_000_000
        self.assertEqual(image_index(24_999_999, times), 1)
        for stamp in (0, 15_000_000, 24_999_998, 26_100_000, 40_000_000):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                image_index(stamp, times)

    def test_physical_clock_is_not_shifted_and_earlier_image_is_excluded(self):
        stamps = np.arange(6) * 5_000_000 + 20_000_000
        positions = np.array([[0, 0, 1], [0, 0, 1.1], [0, 0, 1.2],
                              [0.1, 0, 1.2], [0.8, 0, 1.2], [1.3, 0, 1.2]])
        images = {1: {"source_stamp_ns": 24_999_999}, 3: {"source_stamp_ns": 35_000_000}}
        lift, depart = events(stamps, {}, {"Parcel": positions}, [0, 55, 0, 25, 0, 0], native_images=images)
        self.assertEqual(lift["source_stamp_ns"], 25_000_000)
        self.assertEqual(lift["sim_time_s"], 0.025)
        self.assertEqual(lift["first_visible_s"], 0.035)
        self.assertEqual(lift["visible_evidence_ref"], "sensors#/dynanav/depth@35000000")
        self.assertIsNone(depart["first_visible_s"])
        self.assertIsNone(lift["first_reported_s"])
