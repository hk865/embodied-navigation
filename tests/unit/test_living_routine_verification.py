"""私卷新增日常动作证据须由原输入复算。旧收据缺少记录时不补猜。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.simulation.street.living.qa import sheet
from embodied_navigation.simulation.street.living.routine_evidence import routine_evidence
from embodied_navigation.simulation.street.living.verification import verify_routine


class VerifyRoutine(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.score = root / "private" / "score"
        self.score.mkdir(parents=True)
        self.qa = self.score / "qa.json"
        self.layout = root / "config" / "district.json"
        self.layout.parent.mkdir()
        self.plan = {"layout": self.layout.name}
        atomic_write_json(self.layout, {})
        self.ledger = dict(routine_evidence_recorded=True, config={self.layout.name: sha256_file(self.layout)})
        director = dict(props=[])
        times = np.array([.1])
        frames = dict(times=times, bodies=np.zeros((1, 1, 2, 7)), labels=np.array([["chat"]]))
        sight = dict(times=times, stamp_ns=np.array([100_000_000]), actor_pixels=np.array([[50]]),
                     head_pixels=np.array([[25]]), prop_pixels=np.zeros((1, 0)))
        row = dict(kind="chat", ground_truth_category="hard_negative_benign", event_id="chat", index=0,
                   physical_onset_s=.1, end_s=.1, end_exclusive=False, first_target_visible_s=.1,
                   first_unoccluded_visible_s=.1, first_diagnostic_visible_s=.1, visible_source_stamp_ns=100_000_000)
        self.book = sheet([row], [], sight, [], {}, director)
        self.proof = routine_evidence(self.book, [row], sight, director, frames, {})
        (self.score / "events.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        atomic_write_json(self.score.parent / "director.json", director)
        np.savez(self.score.parent / "frames.npz", **frames)
        np.savez(self.score / "sightings.npz", **sight)
        atomic_write_json(self.qa, dict(self.book, routine_evidence=self.proof))

    def check(self):
        return verify_routine(self.score, self.ledger, self.plan, sha256_file)

    def test_legacy_receipt_is_explicit_and_missing_proof_is_not_a_pass(self):
        atomic_write_json(self.qa, self.book)
        with self.assertRaisesRegex(ValueError, "封存声明"):
            self.check()
        self.ledger.pop("routine_evidence_recorded")
        self.assertEqual(self.check(), dict(status="not_recorded"))
        atomic_write_json(self.qa, dict(self.book, routine_evidence=self.proof))
        with self.assertRaisesRegex(ValueError, "封存声明"):
            self.check()

    def test_recompute_every_source_exposure_not_only_totals(self):
        self.assertEqual(self.check()["joint_supported"], 1)
        self.proof["events"][0]["joint"]["first_stamp_ns"] += 1
        atomic_write_json(self.qa, dict(self.book, routine_evidence=self.proof))
        with self.assertRaisesRegex(ValueError, "实测姿态"):
            self.check()
        atomic_write_json(self.layout, dict(changed=True))
        with self.assertRaisesRegex(ValueError, "绑定"):
            self.check()
