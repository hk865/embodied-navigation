"""整帧文字与私有几何必须逐曝对应，不得跨帧拼配、纠字或从邻店借门牌。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.simulation.street.living.reading import (
    assign_boxes, compare, match_boxes, sampled, verify_exposures,
)


CAMERA = PinholeCamera(100., 100., 50., 40.)
VIEW = np.array([[-1., 0., 0., 0.], [0., 0., 1., 0.], [0., 1., 0., 0.], [0., -1., -5., 1.]])
SIGN = dict(text="TEA ROOM", number="07", xyz_m=[0., 0., 1.], size_m=[3., 1.])


def box(text, u=36):
    return dict(text=text, score=.98, quad=[[u-3, 39], [u+3, 39], [u+3, 41], [u-3, 41]])


class ExposureTests(TestCase):
    def test_clock_without_resizing_the_evidence_set(self):
        self.assertEqual([i for i in range(12) if sampled(i, 100, 500)], [0, 5, 10])
        self.assertEqual([i for i in range(12) if sampled(i, 100, 250)], [0, 3, 5, 8, 10])
        self.assertTrue(all(sampled(i, 100, None) for i in range(12)))
        self.assertTrue(all(sampled(i, 100, 80) for i in range(12)))

    def test_exposure_alignment_rejects_even_one_nanosecond_difference(self):
        frames = [dict(stamp_ns=t, rgb_sha256=str(t)) for t in [100, 200]]
        views = {100: VIEW, 200: VIEW}
        raw = [(100, "100"), (200, "200")]
        result = verify_exposures(frames, np.array([100, 200, -1]), views, raw, 2)
        self.assertEqual(result.tolist(), [True, True, False])
        for stamps in ([100, 199], [100, 201], [200, 100], [100, 100], [100, -1]):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                verify_exposures(frames, np.array(stamps), views, raw, 2)
        with self.assertRaises(ValueError):
            verify_exposures(frames, np.array([100, 200]), views, [(100, "999"), raw[1]], 2)


class TextBoxesTests(TestCase):
    def test_legacy_and_opposite_walls_front_only(self):
        signs = [SIGN, dict(SIGN, normal_y=-1)]
        self.assertEqual(assign_boxes([box("07"), box("07", 84)], signs, VIEW, CAMERA), [[0], []])
        reverse = VIEW.copy()
        reverse[0, 0], reverse[1, 2] = 1., -1.
        self.assertEqual(assign_boxes([box("07")], signs, reverse, CAMERA), [[], [0]])

    def test_same_ray_cannot_support_two_shops(self):
        nearer = dict(SIGN, xyz_m=[0., 2., 1.])
        self.assertEqual(assign_boxes([box("07")], [SIGN, nearer], VIEW, CAMERA), [[], [0]])

    def test_strict_and_folded_keep_leading_zero_and_punctuation(self):
        exact = match_boxes([box("TEA ROOM"), box("07", 61)], [0, 1], SIGN)
        self.assertTrue(exact["strict"]["pair"])
        folded = match_boxes([box("TeaRoom"), box(" 07", 61)], [0, 1], SIGN)
        self.assertTrue(folded["folded"]["pair"])
        self.assertFalse(folded["strict"]["pair"])
        for code in ("7", "O7", "07|", "０７"):
            with self.subTest(code=code):
                read = match_boxes([box("TEA ROOM"), box(code, 61)], [0, 1], SIGN)
                self.assertFalse(read["folded"]["number"])
                self.assertEqual(read["other_boxes"], [1])

    def test_no_combined_or_duplicated_geometry_credit(self):
        merged = match_boxes([box("07  TEA ROOM")], [0], SIGN)
        self.assertEqual(merged["merged_boxes"], [0])
        self.assertFalse(merged["folded"]["pair"])
        duplicate = box("07")
        duplicate["quad"].reverse()
        self.assertFalse(match_boxes([box("TEA ROOM"), duplicate], [0, 1], SIGN)["strict"]["pair"])
        parts = [box("TEA"), box("ROOM", 48), box("07", 61)]
        self.assertFalse(match_boxes(parts, [0, 1, 2], SIGN)["folded"]["pair"])


class ScoreTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.frames = [dict(stamp_ns=t, index=i, rgb_sha256=str(i)) for i, t in enumerate((100, 200, 300))]
        self.views = {f["stamp_ns"]: VIEW for f in self.frames}
        name, number = box("TEA ROOM"), box("07", 61)
        self.readings = [dict(index=i, rgb_sha256=str(i), boxes=b)
                         for i, b in enumerate([[name], [number], [name, number]])]

    def score(self, pixels):
        report = compare(self.frames, self.readings, [SIGN], np.array(pixels)[:, None],
                         self.views, CAMERA, self.path, 25)
        return report["signs"][0]

    def test_same_exposure_and_minimum_pixel_support(self):
        result = self.score([25, 30, 24])
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["strict"]["name"], 1)
        self.assertEqual(result["strict"]["number"], 1)
        self.assertEqual(result["strict"]["pair_rate"], 0.)
        self.assertIsNone(result["strict"]["first_pair_stamp_ns"])
        last = json.loads((self.path / "matches.jsonl").read_text().splitlines()[-1])
        self.assertFalse(last["eligible"])
        self.assertNotIn("strict", last)
        supported = self.score([25, 30, 25])
        self.assertEqual(supported["strict"]["pair_rate"], 1/3)
        self.assertEqual(supported["strict"]["first_pair_stamp_ns"], 300)

    def test_no_supported_sample_is_undefined(self):
        self.frames[2]["index"] = None
        self.readings.pop()
        result = self.score([1, 24, 25])
        self.assertEqual(result["supported_full"], 1)
        self.assertEqual(result["eligible"], 0)
        self.assertIsNone(result["folded"]["pair_rate"])

    def test_reject_wrong_pixels_or_missing_read(self):
        self.readings[1]["rgb_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.score([25, 25, 25])
        self.readings.pop(1)
        with self.assertRaises(ValueError):
            self.score([25, 25, 25])
