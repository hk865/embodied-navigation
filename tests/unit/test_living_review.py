"""一键私卷验收不能混场、重复发起回放，或把缺证与计分不通过写成通过。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from embodied_navigation.visualization import living_review as review


class LivingReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "runs/street-game-simulation"
        self.run = self.base / "current"
        self.kit = self.root / "kit"
        self.replay = self.base / "earlier"

    def test_new_replay_uses_only_sealed_input_and_does_not_receive_answers(self):
        alerts = self.run / "alerts.json"
        answers = self.run / "answers.json"
        with patch.object(review, "replay", return_value=self.replay) as make, \
                patch.object(review.os, "execve") as execute:
            review.prepare_review(self.run, self.root, self.kit, domain=27, reports=alerts, answers=answers, ocr=True)
        make.assert_called_once_with(self.run, 27, self.root, indexed_views=True)
        _, cmd, env = execute.call_args.args
        self.assertEqual(cmd[3:], [str(self.run), "--replay", str(self.replay), "--isaac-root", str(self.kit),
                                  "--reports", str(alerts), "--answers", str(answers), "--ocr"])
        self.assertNotIn("--lio-prefix", cmd)
        self.assertEqual(env["ROS_DOMAIN_ID"], "27")

    def test_existing_replay_does_not_start_another_mapper(self):
        with patch.object(review, "replay") as make, patch.object(review.os, "execve") as execute:
            review.prepare_review(self.run, self.root, self.kit, previous=self.replay)
        make.assert_not_called()
        self.assertNotIn("--domain", execute.call_args.args[1])

    def test_receipt_reuses_verified_bag_with_original_message_support(self):
        ref = {"reproduce": ["replay", "--domain", "27", "--lio-prefix", "prefix"]}
        args = ["review", "current", "--replay", "previous", "--isaac-root", "kit"]
        recipe = review._recipe(ref, args)
        self.assertEqual(recipe[2:], args + ["--lio-prefix", "prefix"])
        self.assertNotIn("--domain", recipe)
        self.assertEqual(review._recipe(ref, recipe[2:]), recipe)
        self.assertEqual(review._recipe({}, args)[2:], args)

    def test_cross_run_or_external_replay_stops_before_evaluation(self):
        with patch.object(review, "data_root", return_value=self.root), \
                patch.object(review, "verified_replay_source", return_value=(self.base / "other", {}, {})), \
                patch.object(review, "audit_performance") as audit:
            for source in (self.replay, self.root / "foreign"):
                with self.assertRaises(ValueError):
                    review.review_patrol(self.run, source, self.kit)
            audit.assert_not_called()

    def test_relative_links_and_distinct_outcomes(self):
        folder = self.run / "private/review"
        folder.mkdir(parents=True)
        files = {
            "boundary": ["manifest.json"], "verification": ["checks.json"],
            "replay": ["manifest.json"], "determinism": ["private/result.json"],
            "score": ["events.jsonl", "scorecard.json", "questions.json", "qa.json"],
            "performance": ["REPORT.md"], "video": ["review.mp4"], "localization": ["private/scores.json"],
        }
        paths = {key: self.base / key for key in files}
        for key, names in files.items():
            for name in names:
                p = paths[key] / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
        obs = dict(physical_path_m=28., coverage=.321, complete_in_order=False, reached=1, motion_request_count=3,
                   collisions=0, startles=1, visible_emergencies=0, emergencies=1, submitted=False)
        data = dict(episode="patrol", population=18, seed=123, observations=obs, sensor_counts={"sample": 5},
                    fixed_input_exact=True, parked=True, safety_gate_passed=False, replay_accuracy={"preserved": None})
        summary = review._summary(folder, paths, data)
        self.assertIn("报警误报 | 无提交", summary)
        self.assertIn("安全 | 未通过", summary)
        self.assertIn("精度未退化 | 缺证", summary)
        self.assertIn("按序走完 | 未通过", summary)
        self.assertNotIn(str(self.root), summary)
        obs.update(submitted=True, false_positives=0)
        self.assertIn("报警误报 | 0", review._summary(folder, paths, data))
        movie = paths["video"] / "review.mp4"
        movie.unlink()
        with self.assertRaises(ValueError):
            review._summary(folder, paths, data)
        movie.symlink_to(paths["score"] / "qa.json")
        with self.assertRaises(ValueError):
            review._summary(folder, paths, data)
