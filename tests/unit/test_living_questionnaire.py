"""公共终局问卷不读场次，私有判卷以原始提交和当场证据为准。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from embodied_navigation.simulation.street.living.qa import grade
from embodied_navigation.simulation.street.living.questionnaire import (
    BENIGN, EMERGENCIES, KINDS, OUTCOMES, UNATTRIBUTED, prompts, questionnaire,
)
from embodied_navigation.simulation.street.living.verification import verify_grade, verify_submission


class FixedQuestionsTests(unittest.TestCase):
    def test_standalone_without_site_data_or_scene(self):
        root = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, "-SB", str(root / "scripts/print_living_questions.py")]
        with TemporaryDirectory() as folder:
            env = dict(PYTHONPATH=str(root / "src"), PYTHONUTF8="1")
            public = subprocess.check_output(cmd, cwd=folder, env=env)
            denied = subprocess.run([*cmd, "--run", "episode"], cwd=folder, env=env, capture_output=True)
            self.assertNotEqual(denied.returncode, 0)
            self.assertFalse(os.listdir(folder))
        self.assertEqual(json.loads(public), questionnaire())

    def test_same_keys_order_and_neutral_vocabulary(self):
        data = questionnaire()
        self.assertEqual(set(data), {"questions", "instructions", "vocabulary"})
        self.assertEqual(len(data["questions"]), 12)
        for source, public in zip(prompts(), data["questions"]):
            self.assertEqual({**source, "format": public["format"]}, public)
            self.assertTrue(public["format"])
        vocab = data["vocabulary"]
        self.assertEqual(vocab["异常"], sorted(KINDS[k] for k in EMERGENCIES))
        self.assertEqual(vocab["日常"], sorted([KINDS[k] for k in BENIGN] + [UNATTRIBUTED]))
        self.assertEqual(vocab["结局"], sorted(OUTCOMES.values()))
        self.assertEqual(set(OUTCOMES), set(EMERGENCIES))

    def test_counting_objects_keep_all_keys_and_types(self):
        book = dict(questions=[dict(id="c", answer={"招手": 1})])
        for wrong in ({"招手": True}, {"招手": 1.0}, {"招 手": 5, "招手": 1}):
            self.assertEqual(grade(book, {"c": wrong})["incorrect"], ["c"])
        self.assertEqual(grade(book, {"c": {" 招 手 ": 1}})["correct"], ["c"])


class OriginalAnswerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name).resolve() / "run"
        self.score = self.run / "private" / "score"
        self.score.mkdir(parents=True)
        self.answer = self.run / "submitted.json"
        self.answer.write_text('{"a":1,"b":0,"d":true}', encoding="utf-8")
        self.ledger = dict(answers_sha256=hashlib.sha256(self.answer.read_bytes()).hexdigest(),
                           reproduce=["score", "--answers", str(self.answer)])
        self.public = [dict(id=k, question=f"历史题干 {k}") for k in "abcd"]
        self.sheet = dict(questions=[dict(**q, answer=1, scorable=q["id"] != "d") for q in self.public])
        self.save()

    def save(self):
        (self.score / "questions.json").write_text(json.dumps(self.public), encoding="utf-8")
        (self.score / "qa.json").write_text(json.dumps(self.sheet), encoding="utf-8")

    def test_no_submission_is_distinct_from_a_blank_sheet(self):
        self.assertIsNone(verify_submission(self.run, {"reproduce": []}, False, "answers"))
        verify_grade(self.score, None, {})
        blank = grade(self.sheet, {})
        self.assertEqual(blank["missing"], list("abc"))
        self.assertEqual(blank["accuracy"], 0)
        with self.assertRaisesRegex(ValueError, "缺少原始"):
            verify_grade(self.score, None, {"qa_scoring": blank})

    def test_historical_wording_rechecked_against_answer_bytes(self):
        response = verify_submission(self.run, self.ledger, True, "answers")
        result = grade(self.sheet, response)
        self.assertEqual(result, dict(correct=["a"], incorrect=["b"], missing=["c"], excluded=["d"],
                                      graded_questions=3, accuracy=1/3))
        verify_grade(self.score, response, dict(qa_scoring=result))
        with self.assertRaisesRegex(ValueError, "成绩"):
            verify_grade(self.score, response, dict(qa_scoring=dict(result, accuracy=1.)))
        self.answer.write_bytes(self.answer.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "字节"):
            verify_submission(self.run, self.ledger, True, "answers")
        self.answer.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_submission(self.run, self.ledger, True, "answers")

    def test_rejects_overwritten_answer_fields(self):
        self.answer.write_bytes(b'{"a":2,"a":1}')
        with self.assertRaisesRegex(ValueError, "重复键"):
            verify_submission(self.run, self.ledger, True, "answers")

    def test_public_projection_must_match_without_any_extra_detail(self):
        for change in (dict(answer=1), dict(scorable=False), dict(question="提示"), dict(evidence_refs=[])):
            self.public[0] = dict(id="a", question="历史题干 a")
            self.public[0].update(change)
            self.save()
            with self.assertRaisesRegex(ValueError, "公共问卷"):
                verify_grade(self.score, None, {})
        self.public[0] = self.public[1]
        self.sheet["questions"][0] = self.sheet["questions"][1]
        self.save()
        with self.assertRaisesRegex(ValueError, "重复题号"):
            verify_grade(self.score, None, {})
