"""封存验证覆盖合法零接触、少一条惊扰、同时间换轨和降级为旧场。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.simulation.street.living.evidence import (
    FILES, IMU, TRUTH, ledger_receipt, seal, verify_reference, verify_seal,
)


class CaptureEvidenceTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        self.private = self.run / "private"
        for name in FILES:
            path = self.run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.events = self.private / "events.jsonl"
        self.events.write_text('{"kind":"walk"}\n{"kind":"social_startle_penalty"}\n')
        receipt = ledger_receipt(self.private, (0, 2))
        atomic_write_json(self.private / "episode.json", dict(ledgers=receipt))
        self.meta = dict(director="private/plan.json", capture_seal_required=True)
        self.audit = dict(stamps={IMU: dict(received=3, expected=3, first_ns=20_000_000, last_ns=30_000_000)})
        times = [.020, .025, .030]
        self.positions = [dict(time=t, position=[1., 2., 3.], quat_wxyz=[1., 0., 0., 0.], velocity=[0.]*3)
                          for t in times]
        self.save()
        np.savez(self.private / "motion_samples.npz", times=times, robot=np.tile([1., 2., 3., 0., 0., 0., 1.], (3, 1)))
        self.meta["capture_seal"] = seal(self.run)

    def save(self):
        (self.run / TRUTH).write_text("".join(json.dumps(row)+"\n" for row in self.positions))

    def test_empty_contacts_are_valid_but_truncation_of_an_entire_event_is_not(self):
        self.assertTrue(verify_seal(self.run, self.meta))
        self.events.write_text('{"kind":"walk"}\n')
        with self.assertRaisesRegex(ValueError, "events.jsonl"):
            seal(self.run)
        with self.assertRaisesRegex(ValueError, "events.jsonl"):
            verify_seal(self.run, self.meta)

    def test_revoked_or_partial_seal_cannot_pretend_to_be_legacy(self):
        seal_data = self.meta.pop("capture_seal")
        with self.assertRaisesRegex(ValueError, "摘要"):
            verify_seal(self.run, self.meta)
        del self.meta["capture_seal_required"]
        with self.assertRaisesRegex(ValueError, "摘要"):
            verify_seal(self.run, self.meta)
        del seal_data["private/contacts.jsonl"]
        with self.assertRaisesRegex(ValueError, "范围"):
            verify_seal(self.run, dict(self.meta, capture_seal=seal_data))

    def test_pose_time_grid_preserved_but_another_source_is_rejected(self):
        self.assertTrue(verify_reference(self.run, self.meta, self.audit)["capture_sealed"])
        self.positions[1]["position"][2] += .01
        self.save()
        with self.assertRaisesRegex(ValueError, "truth_scoring_stream"):
            verify_reference(self.run, self.meta, self.audit)
        with self.assertRaisesRegex(ValueError, "读回"):
            verify_reference(self.run, dict(self.meta, capture_seal=seal(self.run)), self.audit)

    def test_legacy_go2_scene_reports_that_it_lacks_an_original_seal(self):
        self.meta = dict(director="private/plan.json")
        atomic_write_json(self.private / "episode.json", {})
        self.assertEqual(verify_reference(self.run, self.meta, self.audit),
                         dict(capture_sealed=False, independent_readback_steps=3))
        self.positions[1]["quat_wxyz"] = [0., 1., 0., 0.]
        self.save()
        with self.assertRaisesRegex(ValueError, "读回"):
            verify_reference(self.run, self.meta, self.audit)
