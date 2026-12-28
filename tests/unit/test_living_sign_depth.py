"""只在私有补录中核对店名框、门牌框与原始深度，不改整牌原分。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.simulation.street.living import reading_qa
from embodied_navigation.simulation.street.living.reading import compare
from embodied_navigation.simulation.street.living.visibility import sign_surfaces
from embodied_navigation.simulation.street.storefront_review import observed_surface


class SignDepth(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.camera = PinholeCamera(100., 100., 50., 40.)
        self.view = np.array([[-1., 0., 0., 0.], [0., 0., 1., 0.], [0., 1., 0., 0.], [0., -1., -5., 1.]])
        self.sign = dict(text="CAFE", number="04", xyz_m=[0., 0., 1.], size_m=[3., 1.])
        self.depth = np.full((80, 100), 5.)
        self.frames = [dict(index=0, stamp_ns=100, rgb_sha256="image")]
        self.observations = [dict(index=0, rgb_sha256="image", boxes=[
            dict(text="CAFE", quad=[[33, 39], [39, 39], [39, 41], [33, 41]]),
            dict(text="04", quad=[[58, 39], [64, 39], [64, 41], [58, 41]])])]

    def check(self, *, disputed=0, pairs=None):
        points = next(sign_surfaces({"signs": [self.sign]}))
        n = observed_surface(points, self.view, self.camera, self.depth)
        self.pixels = np.array([[n-disputed]])
        data = [(100, self.camera, self.depth)] if pairs is None else pairs
        summary = compare(self.frames, self.observations, [self.sign], self.pixels,
                          {100: self.view}, self.camera, self.out, 25, depth_pairs=data)
        row = json.loads((self.out / "matches.jsonl").read_text())
        entry = summary["signs"][0]
        self.assertEqual(entry["eligible"], 1)
        self.assertEqual(entry["strict"]["pair"], 1)
        self.assertEqual(entry["depth_strict"]["pair"], int(row["depth_support"]["strict"]["pair"]))
        return row["depth_support"]

    def test_foreground_text_cannot_complete_a_visible_background_number(self):
        self.assertEqual(self.check()["boxes"], [0, 1])
        for d in (3., np.nan, np.inf, 6.):
            with self.subTest(depth=d):
                self.depth[36:45, 30:43] = d
                result = self.check()
                self.assertGreater(self.pixels[0, 0], 1000)
                self.assertEqual(result["boxes"], [1])
                self.assertFalse(result["strict"]["pair"])

    def test_center_and_majority_guard_against_complementary_occlusions(self):
        self.depth[40, 36] = 3.
        self.assertEqual(self.check()["boxes"], [1])
        self.depth[36:45, 30:43] = 3.
        self.depth[40, 36] = 5.
        self.assertEqual(self.check()["boxes"], [1])
        self.depth.fill(5.)
        self.assertEqual(self.check(disputed=1)["boxes"], [])

    def test_depth_must_match_every_exposure_and_calibration(self):
        valid = (100, self.camera, self.depth)
        other = PinholeCamera(101., 100., 50., 40.)
        for pairs in ([], [valid, valid], [(101, self.camera, self.depth)], [(100, other, self.depth)]):
            with self.subTest(size=len(pairs)), self.assertRaises(ValueError):
                self.check(pairs=pairs)
        self.frames.append(dict(index=None, stamp_ns=200, rgb_sha256="second"))
        with self.assertRaises(ValueError):
            self.check()

    def test_private_appendix_cannot_assert_a_pair_after_removing_the_word_boxes(self):
        self.check()
        for file, rows in (("frames.jsonl", self.frames), ("ocr.jsonl", [{"engine": {}}, *self.observations])):
            (self.out / file).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        ledger = self.out / "matches.jsonl"
        entry = json.loads(ledger.read_text())
        stamps = np.array([100])
        for indices in ([], [0], [0, 0, 1], [-2, 1], [True, 1]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                ledger.write_text(json.dumps(dict(entry, boxes=indices)) + "\n", encoding="utf-8")
                list(reading_qa._exposures(self.out, [self.sign], stamps, self.pixels, stamps, stamps))

    def test_disputed_depth_cannot_be_resealed_as_a_confirmed_pair(self):
        self.check(disputed=1)
        for file, rows in (("frames.jsonl", self.frames), ("ocr.jsonl", [{"engine": {}}, *self.observations])):
            (self.out / file).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        ledger = self.out / "matches.jsonl"
        entry = json.loads(ledger.read_text())
        stamps = np.array([100])
        result = list(reading_qa._exposures(self.out, [self.sign], stamps, self.pixels, stamps, stamps))[0]
        self.assertEqual(result["result"], "strict_pair")
        self.assertFalse(result["depth_strict_pair"])
        entry["depth_support"]["strict"] = entry["strict"]
        ledger.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            list(reading_qa._exposures(self.out, [self.sign], stamps, self.pixels, stamps, stamps))
