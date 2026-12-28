"""整帧文字与私有几何必须逐曝对应，不得跨帧拼配、纠字或从邻店借门牌。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.simulation.street.living.qa import sheet
from embodied_navigation.simulation.street.living.reading_qa import append_reading_evidence, frontage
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


class QuestionEvidenceTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = run = Path(temp.name).resolve()
        private = run / "private"
        self.score = score = private / "score"
        self.out = out = private / "reading-sample"
        score.mkdir(parents=True)
        out.mkdir()
        (run / "config").mkdir()
        self.signs = [SIGN, dict(SIGN, text="POST", number="09", xyz_m=[0., -1., 1.]),
                      dict(SIGN, text="ART", number="03", xyz_m=[3.8, 0., 1.])]
        atomic_write_json(private / "director.json", dict(signs=self.signs))
        atomic_write_json(private / "plan.json", dict(layout="street.json"))
        atomic_write_json(run / "config/street.json", dict(road=dict(y=[5., 7.])))
        times = np.arange(1, 321) * .005
        robot = np.zeros((len(times), 7))
        robot[:, 0], robot[:, 1] = np.linspace(-2., 2., len(times)), 4.
        robot[:, 6] = 1.
        motion = dict(times=times, robot=robot)
        np.savez(private / "motion_samples.npz", **motion)
        stamps = np.arange(1, 17, dtype=np.int64) * 100_000_000
        stamps[2] -= 1
        stamps[-1] = -1
        pixels = np.zeros((len(stamps), 3), dtype=np.int32)
        pixels[1:, 0] = 25
        pixels[0, 0] = 24
        pixels[1::2, 2] = 37
        pixels[-1] = 800
        sight = dict(times=times[19::20], stamp_ns=stamps, sign_pixels=pixels)
        np.savez(score / "sightings.npz", **sight)
        atomic_write_json(score / "qa.json", sheet([], self.signs, sight, [], motion, {}))
        bindings = dict(source_bag=run.name + "/sensors", source_commit="abcd", files={"raw": "hash"},
                        calibration={"fx": 100})
        atomic_write_json(run / "manifest.json", dict(status="recorded", commit="abcd"))
        atomic_write_json(run / "audit.json", dict(complete=True))
        source = dict(**bindings, status="reviewed", inputs={"motion_samples.npz": sha256_file(private / "motion_samples.npz")},
                      config={"street.json": sha256_file(run / "config/street.json")},
                      outputs={k: sha256_file(score / k) for k in ("qa.json", "sightings.npz")})
        atomic_write_json(score / "manifest.json", source)
        name, number = box("TEA ROOM"), box("07", 61)
        words = [[name, number], [name], [number], [box("07 TEA ROOM")], [],
                 [box("TeaRoom"), number], [name, number], [name, box("07")]]
        observations = [dict(index=i, rgb_sha256=str(i*2), boxes=items) for i, items in enumerate(words)]
        frames = [dict(index=i//2 if i % 2 == 0 else None, rgb_sha256=str(i), stamp_ns=int(t))
                  for i, t in enumerate(stamps[:-1])]
        self.save_rows(out / "frames.jsonl", frames)
        self.save_rows(out / "ocr.jsonl", [dict(engine={}), *observations])
        self.summary = compare(frames, observations, self.signs, pixels[:-1],
                               {f["stamp_ns"]: VIEW for f in frames}, CAMERA, out, 25)
        atomic_write_json(out / "summary.json", self.summary)
        digests = {k: sha256_file(out / k) for k in ("frames.jsonl", "ocr.jsonl", "matches.jsonl", "summary.json")}
        self.receipt = dict(**bindings, ground_truth="private/score", source_manifest=sha256_file(run / "manifest.json"),
                            audit_sha256=sha256_file(run / "audit.json"), recognition_complete=True,
                            recognition_sha256={k: digests[k] for k in ("frames.jsonl", "ocr.jsonl")},
                            inputs={str(p.relative_to(run)): sha256_file(p) for p in
                                    (score / "manifest.json", score / "sightings.npz",
                                     private / "director.json", private / "plan.json")}, outputs=digests)

    def save_rows(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def append(self):
        append_reading_evidence(self.run, self.score, self.out, self.receipt, self.summary)
        return load_json(self.out / "qa_signs.json")

    def test_passed_visible_sampled_and_strict_pairs_are_independent(self):
        qa = (self.score / "qa.json").read_bytes()
        original = dict(self.receipt["outputs"])
        table = self.append()
        self.assertEqual(table["question_id"], "q001")
        self.assertEqual(table["geometry_answer"], [["ART", "03"], ["TEA ROOM", "07"]])
        self.assertEqual(table["strict_pairs_in_question_order"], [["TEA ROOM", "07"]])
        self.assertEqual(table["passed_signs"], 2)
        self.assertEqual(table["visible_signs"], 2)
        self.assertEqual(table["sampled_visible_signs"], 1)
        self.assertEqual(table["strict_signs"], 1)
        self.assertEqual(table["visible_without_sample"], [2])
        self.assertEqual(table["sampled_without_strict_pair"], [])
        self.assertIsNone(table["all_visible_confirmed"])
        tea, post, art = table["targets"]
        self.assertTrue(tea["passed"] and tea["visible"] and tea["strict_pair_observed"])
        self.assertTrue(post["passed"])
        self.assertFalse(post["visible"])
        self.assertIsNone(post["strict_pair_observed"])
        self.assertFalse(art["passed"])
        self.assertTrue(art["visible"])
        self.assertIsNone(art["strict_pair_observed"])
        self.assertEqual(tea["first_visible_stamp_ns"], 200_000_000)
        self.assertEqual(tea["first_pair_stamp_ns"], 1_300_000_000)
        self.assertEqual(tea["counts"], dict(strict_pair=1, merged=1, misread=4, no_text=1,
                                              unsampled=7, not_visible=1))
        self.assertEqual(qa, (self.score / "qa.json").read_bytes())
        for name, digest in original.items():
            self.assertEqual(digest, table["reading_sha256"][name])
            self.assertEqual(digest, sha256_file(self.out / name))
        for name, digest in self.receipt["outputs"].items():
            self.assertEqual(sha256_file(self.out / name), digest)
        with self.assertRaises(ValueError):
            self.append()

    def test_original_timestamps_and_exclusive_frame_classes(self):
        self.append()
        rows = [json.loads(line) for line in (self.out / "qa_sign_frames.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 15 * len(self.signs))
        tea = [r for r in rows if not r["sign"]]
        self.assertEqual(tea[0]["result"], "not_visible")
        self.assertEqual(tea[1]["result"], "unsampled")
        self.assertEqual(tea[2]["stamp_ns"], 299_999_999)
        self.assertEqual(tea[2]["physical_step_ns"], 300_000_000)
        self.assertEqual(tea[2]["misread_reason"], "name_only")
        self.assertEqual(tea[4]["misread_reason"], "number_only")
        self.assertEqual(tea[6]["result"], "merged")
        self.assertEqual(tea[8]["result"], "no_text")
        self.assertEqual(tea[10]["misread_reason"], "folded_only")
        self.assertEqual(tea[12]["assigned_text"], ["TEA ROOM", "07"])
        self.assertEqual(tea[12]["result"], "strict_pair")
        self.assertEqual(tea[14]["misread_reason"], "overlapping_boxes")

    def test_other_run_and_unsealed_recognition_rejected(self):
        self.receipt["recognition_complete"] = False
        with self.assertRaises(ValueError):
            self.append()
        self.receipt["recognition_complete"] = True
        self.receipt["source_bag"] = "foreign/sensors"
        with self.assertRaises(ValueError):
            self.append()
        with self.assertRaises(ValueError):
            append_reading_evidence(self.run, self.score, self.run / "interactive", self.receipt, self.summary)
        self.assertFalse((self.run / "interactive").exists())

    def test_reject_modified_sealed_outputs_and_motion(self):
        for path in (self.score / "qa.json", self.score / "sightings.npz", self.run / "private/motion_samples.npz",
                     self.run / "private/director.json", self.run / "manifest.json", self.run / "audit.json"):
            with self.subTest(name=path.name):
                content = path.read_bytes()
                path.write_bytes(content + b" ")
                with self.assertRaises(ValueError):
                    self.append()
                path.write_bytes(content)
        self.assertFalse((self.out / "qa_signs.json").exists())

    def test_resealed_wrong_answer_not_accepted_as_visible_names(self):
        qa = load_json(self.score / "qa.json")
        qa["questions"][0]["answer"].reverse()
        atomic_write_json(self.score / "qa.json", qa)
        md = load_json(self.score / "manifest.json")
        md["outputs"]["qa.json"] = sha256_file(self.score / "qa.json")
        atomic_write_json(self.score / "manifest.json", md)
        self.receipt["inputs"]["private/score/manifest.json"] = sha256_file(self.score / "manifest.json")
        with self.assertRaisesRegex(ValueError, "问卷"):
            self.append()

    def test_reject_one_nanosecond_shift_in_ocr_matches(self):
        file = self.out / "matches.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        rows[3]["stamp_ns"] += 1
        self.save_rows(file, rows)
        self.receipt["outputs"]["matches.jsonl"] = sha256_file(file)
        with self.assertRaisesRegex(ValueError, "时戳"):
            self.append()

    def test_historical_score_without_sealed_questions_is_unavailable(self):
        (self.score / "qa.json").unlink()
        md = load_json(self.score / "manifest.json")
        md["outputs"].pop("qa.json")
        atomic_write_json(self.score / "manifest.json", md)
        self.receipt["inputs"]["private/score/manifest.json"] = sha256_file(self.score / "manifest.json")
        self.assertEqual(self.append()["status"], "unavailable")
        self.assertFalse((self.out / "qa_sign_frames.jsonl").exists())

    def test_passing_requires_motion_across_the_full_frontage(self):
        def crossed(x, y, road=(5., 7.)):
            return frontage(SIGN, np.column_stack((x, np.broadcast_to(y, len(x)))), np.arange(len(x)), road)
        self.assertFalse(crossed([0., 0., 0.], 3.))
        self.assertFalse(crossed([-2., 0., -2.], 3.))
        self.assertFalse(crossed([-2., 0., 2.], -1.))
        self.assertFalse(crossed([-2., 0., 2.], 7.))
        self.assertFalse(crossed([-2., 0., 2.], [3., 4., -1.]))
        self.assertEqual(len(crossed([-2., 0., 2.], 7., (0., 0.))), 1)
        self.assertEqual(len(crossed([-2., 0., 2., 0., -2.], 4.)), 2)

    def test_rejected_changed_ocr_or_unsealed_summary(self):
        with (self.out / "summary.json").open("a", encoding="utf-8") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "发生变化"):
            self.append()
        self.assertFalse((self.out / "qa_signs.json").exists())
