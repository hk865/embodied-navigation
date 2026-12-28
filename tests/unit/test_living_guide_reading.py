"""路牌与店招同角度时不借字，箭头深度与文本命中逐行逐帧计。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street.living.guideposts import NORMAL, THICKNESS, mounts
from embodied_navigation.simulation.street.living.reading import assign_boxes, compare
from embodied_navigation.simulation.street.living.reading_guides import GuideEvidence, open_guides, regions


class GuideGeometry(unittest.TestCase):
    def setUp(self):
        self.camera = PinholeCamera(500., 500., 200., 120.)
        self.depth = np.full((240, 400), 5. - THICKNESS/2)
        self.a = dict(text="Park", quad=[[144, 90], [196, 90], [196, 110], [144, 110]])
        self.b = dict(text="tea", quad=[[144, 130], [196, 130], [196, 150], [144, 150]])
        self.face("north")

    def face(self, direction):
        normal = np.r_[NORMAL[direction], 0.]
        center = np.array([0., 0., 1.])
        up = np.array([0., 0., 1.])
        inv = np.eye(4)
        inv[:3, :3] = np.stack((np.cross(up, normal), up, normal))
        inv[3, :3] = center + 5. * normal
        self.view = np.linalg.inv(inv)
        self.guides = GuideEvidence(list(regions("junction", center, normal, [("Park", "right"), ("Tea", "left")])))

    def detect(self, stamp, boxes, depth):
        assignment = assign_boxes(boxes, self.guides.plane, self.view, self.camera)
        self.guides.accept(stamp, self.view, self.camera, depth, boxes, assignment)
        return self.guides.summary()["rows"]

    def test_all_four_cardinal_faces_and_both_rows(self):
        for direction in NORMAL:
            self.face(direction)
            top, bottom = self.detect(99, [self.b, self.a], self.depth)
            self.assertEqual(top["strict_joint"], 1)
            self.assertEqual(bottom["strict"], 0)
            self.assertEqual(bottom["folded_joint"], 1)
            self.assertEqual(top["direction"], "right")
            self.assertEqual(bottom["direction"], "left")
            self.assertEqual(top["first_joint_ns"], 99)
            self.assertEqual(top["readings"][0]["evidence"][0]["index"], 1)

    def test_partial_exposure_cannot_combine_separate_frames(self):
        first = self.depth.copy()
        first[:, :120] = 3.
        top, _ = self.detect(11, [self.a], first)
        self.assertEqual((top["strict"], top["joint_supported"]), (1, 0))
        second = self.depth.copy()
        second[:, 120:] = 3.
        top, _ = self.detect(12, [self.a], second)
        self.assertEqual((top["text_supported"], top["arrow_supported"]), (1, 1))
        self.assertEqual((top["strict_joint"], top["first_joint_ns"]), (0, None))

    def test_center_occlusion_unreadable_despite_rest_of_row(self):
        self.depth[97:104, 166:175] = 1.
        top, _ = self.detect(11, [self.a], self.depth)
        self.assertEqual(top["joint_supported"], 1)
        self.assertEqual(top["folded"], 0)
        self.assertFalse(top["readings"][0]["evidence"][0]["center_supported"])

    def test_identical_overlapping_rows_are_disputed(self):
        self.guides.plane *= 2
        self.guides.surfaces *= 2
        self.guides.targets.extend([r.copy() for r in self.guides.targets])
        result = self.detect(11, [self.a], self.depth)
        self.assertFalse(any(x["text_supported"] or x["arrow_supported"] for x in result))

    def test_nearest_guide_does_not_give_name_to_shop(self):
        sign = dict(text="Park", number="00", xyz_m=[0., -3., 1.], size_m=[4., 2.])
        frames = [dict(stamp_ns=101, index=0, rgb_sha256="a"), dict(stamp_ns=102, index=None, rgb_sha256="b")]
        with TemporaryDirectory() as folder:
            dst = Path(folder)
            result = compare(frames, [dict(index=0, boxes=[self.a], rgb_sha256="a")], [sign], np.full((2, 1), 0),
                             {101: self.view}, self.camera, dst, 25,
                             depth_pairs=[(t, self.camera, self.depth) for t in (101, 102)], guides=self.guides)
            self.assertEqual(json.loads((dst / "matches.jsonl").read_text())["boxes"], [])
        self.assertEqual(result["signs"][0]["strict"]["name"], 0)
        self.assertEqual(self.guides.count, 1)
        self.assertEqual(self.guides.targets[0]["strict_joint"], 1)

    def test_back_facing_surface_is_not_credited(self):
        self.view[3, 2] = 5.
        top, _ = self.detect(44, [self.a], self.depth)
        self.assertIsNone(top["best"])
        self.assertEqual(top["arrow_supported"], 0)


class GuideBinding(unittest.TestCase):
    def test_textures_layout_and_installation_must_match(self):
        with TemporaryDirectory() as folder:
            run = Path(folder).resolve()
            config, private = run / "config", run / "private"
            config.mkdir()
            private.mkdir()
            plan = dict(layout="street.json")
            file = config / plan["layout"]
            file.write_text("{}", encoding="utf-8")
            self.assertIsNone(open_guides(run, plan, {}, {}))
            layout = dict(crossings=[["one", "two"]], pedestrian_signals=["one", "two"],
                          points=dict(one=dict(xy=[0., 2.]), two=dict(xy=[0., -2.])),
                          guideposts={"one": dict(face="west", rows=[["Park", "right"], ["Tea", "left"]])})
            file.write_text(json.dumps(layout), encoding="utf-8")
            fixtures = [dict(name=kind, xyz_m=[0., y, 2.], angle=yaw) for y, yaw in ((2., 180.), (-2., 0.))
                        for kind in ("lamppost_single_01", "crosswalk_signal_01")]
            for i, (k, at, normal, _) in enumerate(mounts(layout, fixtures)):
                texture = private / f"{i}.png"
                texture.write_bytes(bytes([i]))
                fixtures.append(dict(name="guidepost", pole=k, xyz_m=at.tolist(), texture=texture.name,
                                     angle=np.degrees(np.arctan2(normal[1], normal[0])), sha256=sha256_file(texture)))
            facts = private / "facts.json"
            facts.write_text(json.dumps(dict(furniture=fixtures)), encoding="utf-8")
            receipt = dict(inputs={"facts.json": sha256_file(facts)})
            refs = {}
            self.assertEqual(len(open_guides(run, plan, receipt, refs).targets), 2)
            self.assertEqual(len(refs), 2)
            texture.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "贴图"):
                open_guides(run, plan, receipt, {})
            facts.write_bytes(facts.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "实体记录"):
                open_guides(run, plan, receipt, {})


class WayfindingReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        rows = [dict(joint_supported=1, strict_joint=0, folded_joint=1),
                dict(joint_supported=0, strict_joint=0, folded_joint=0)]
        self.summary = dict(sampled=8, exposures=8, signs=[dict(depth_strict=dict(pair=1))],
                            wayfinding=dict(sampled=8, rows=rows))

    def seal(self):
        summary = self.run / "summary.json"
        qa = self.run / "qa_signs.json"
        summary.write_text(json.dumps(self.summary), encoding="utf-8")
        aux = dict(status="reviewed", visible_signs=1, passed_signs=0, strict_signs=1,
                   reading_sha256={"summary.json": sha256_file(summary)})
        qa.write_text(json.dumps(aux), encoding="utf-8")
        ledger = dict(status="reviewed", outputs={x.name: sha256_file(x) for x in (qa, summary)})
        (self.run / "manifest.json").write_text(json.dumps(ledger), encoding="utf-8")

    def test_no_credit_for_arrow_direction(self):
        from embodied_navigation.visualization.living_review import reading_results

        self.seal()
        store, guide = reading_results(self.run)
        self.assertIn("经过 0", store)
        self.assertIn("入镜 1", store)
        self.assertIn("逐字读对 0", guide)
        self.assertIn("大小写读对 1", guide)
        self.assertIn("没有考核箭头方向识别", guide)
        (self.run / "summary.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "改写"):
            reading_results(self.run)

    def test_no_subsampling_credit(self):
        from embodied_navigation.visualization.living_review import reading_results

        self.summary["sampled"] = 7
        self.seal()
        with self.assertRaisesRegex(ValueError, "部分抽样"):
            reading_results(self.run)
        self.summary["sampled"] = 8
        self.summary["wayfinding"]["sampled"] = 7
        self.seal()
        with self.assertRaisesRegex(ValueError, "缺曝光"):
            reading_results(self.run)
