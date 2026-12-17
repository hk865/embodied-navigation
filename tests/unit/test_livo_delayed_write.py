"""延迟写图收据必须在每个来源帧独立守恒。"""

import csv
import json
from pathlib import Path
import runpy
import tempfile
import unittest


CHECK = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           "experiments/livo-delayed-write/audit.py"))["check"]


class DelayedWriteAudit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "maintenance.csv"
        self.path.with_name("receipt.json").write_text(json.dumps({
            "complete": True, "aft_mapped_to_init": {"n": 21},
        }))
        self.rows = []
        for n in range(1, 22):
            row = dict(frame=n, mode=2, input=1, stable=0, matched=0, far=int(n>11),
                       queued=int(n==11), pending=int(11<=n<16), expired=0, none=0, once=0,
                       early=0, released=int(n==16), submitted=int(n!=11)+int(n==16),
                       accepted=int(n==16), accepted_delayed=int(n==16), tree_ms=.5, select_ms=.1)
            row.update({f"hit_{age}": int(n==11+age and age in (2, 5)) for age in range(1, 11)})
            row.update({f"release_{age}": int(n==16 and age==5) for age in range(5, 11)})
            self.rows.append(row)

    def check(self):
        with self.path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return CHECK(self.path, 2)

    def test_counts_only_insertions(self):
        summary = self.check()
        self.assertEqual((summary["submitted"], summary["accepted"], summary["visits"]), (21, 1, 2))

    def test_wrong_origin_with_unchanged_total(self):
        self.rows[15].update(release_5=0, release_6=1)
        with self.assertRaisesRegex(ValueError, "释放超出"):
            self.check()

    def test_duplicate_vote_in_frame(self):
        self.rows[12]["hit_2"] = 2
        with self.assertRaisesRegex(ValueError, "重访"):
            self.check()

    def test_no_second_vote(self):
        self.rows[12]["hit_2"] = 0
        with self.assertRaisesRegex(ValueError, "支持次数"):
            self.check()
